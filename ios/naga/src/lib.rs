//! WGSL -> Metal Shading Language with naga, behind one C function, for the iPhone app (ios/WGDT, Naga.swift).
//! Bindings: WGSL @group(0) @binding(i) -> MSL [[buffer(i)]]; buffer byte sizes for bounds checks at [[buffer(n_buffers)]].
use std::ffi::{c_char, CStr, CString};

use naga::back::msl;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};

#[repr(C)]
pub struct WgdtMsl {
    /// The MSL source, or null on error.
    pub msl: *mut c_char,
    /// The error message, or null on success.
    pub error: *mut c_char,
    /// The entry point's name in the MSL (naga renames `main`).
    pub entry: *mut c_char,
    pub workgroup: [u32; 3],
    /// The bindings whose byte sizes `_mslBufferSizes` holds, in member order.
    pub sizes: *mut u32,
    pub n_sizes: u32,
    /// Bytes of each workgroup variable the entry point uses, in argument order: Metal allocates threadgroup memory
    /// only through setThreadgroupMemoryLength(_:index:), as wgpu does from the same list.
    pub threadgroup: *mut u32,
    pub n_threadgroup: u32,
}

fn c(s: String) -> *mut c_char {
    CString::new(s).unwrap_or_else(|_| CString::new("(text with a NUL byte)").unwrap()).into_raw()
}

fn translate(wgsl: &str, n_buffers: u32) -> Result<(String, String, [u32; 3], Vec<u32>, Vec<u32>), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| e.emit_to_string(wgsl))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(wgsl))?;
    let ep = module.entry_points.first().ok_or("no entry point")?;
    let mut resources = msl::BindingMap::default();
    let mut sizes = vec![];
    for (_, var) in module.global_variables.iter() {
        let Some(b) = &var.binding else { continue };
        if b.group != 0 || b.binding >= n_buffers {
            return Err(format!("binding @group({}) @binding({}) outside the {n_buffers} buffers", b.group, b.binding));
        }
        let mutable = matches!(var.space, naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE));
        resources.insert(naga::ResourceBinding { group: b.group, binding: b.binding },
                         msl::BindTarget { buffer: Some(b.binding as u8), mutable, ..Default::default() });
        if module.types[var.ty].inner.needs_host_buffer_byte_size(&module.types) {
            sizes.push(b.binding);
        }
    }
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|e| e.to_string())?;
    let used = info.get_entry_point(0);
    let threadgroup = module.global_variables.iter()
        .filter(|(h, var)| var.space == naga::AddressSpace::WorkGroup && !used[*h].is_empty())
        .map(|(_, var)| (layouter[var.ty].size + 15) / 16 * 16) // Metal: a multiple of 16 bytes
        .collect();
    let mut map = msl::EntryPointResourceMap::default();
    map.insert(ep.name.clone(), msl::EntryPointResources { resources, sizes_buffer: Some(n_buffers as u8), ..Default::default() });
    // Buffers: out-of-range reads give zero, writes are dropped. Arrays inside a shader go unchecked and loops get no
    // guard against running forever: each made the matmul kernels slower (tiled up to 7x with both, M4). The kernels in
    // device/kernels keep such indices in range and end every loop; a new kernel must too.
    let policy = BoundsCheckPolicy::ReadZeroSkipWrite;
    let options = msl::Options {
        lang_version: (3, 0),
        per_entry_point_map: map,
        fake_missing_bindings: false,
        bounds_check_policies: BoundsCheckPolicies { index: BoundsCheckPolicy::Unchecked, buffer: policy, image_load: policy, binding_array: policy },
        zero_initialize_workgroup_memory: true, // as WebGPU does
        force_loop_bounding: false,
        ..Default::default()
    };
    let pipeline = msl::PipelineOptions { entry_point: Some((ep.stage, ep.name.clone())), ..Default::default() };
    let (source, tinfo) = msl::write_string(&module, &info, &options, &pipeline).map_err(|e| e.to_string())?;
    let entry = tinfo.entry_point_names.into_iter().next().ok_or("no entry point written")?.map_err(|e| e.to_string())?;
    Ok((source, entry, ep.workgroup_size, sizes, threadgroup))
}

/// # Safety
/// `wgsl` is a NUL-terminated UTF-8 string. Free the result with `wgdt_free`.
#[no_mangle]
pub unsafe extern "C" fn wgdt_wgsl_to_msl(wgsl: *const c_char, n_buffers: u32) -> WgdtMsl {
    let mut out = WgdtMsl { msl: std::ptr::null_mut(), error: std::ptr::null_mut(), entry: std::ptr::null_mut(),
                            workgroup: [0; 3], sizes: std::ptr::null_mut(), n_sizes: 0,
                            threadgroup: std::ptr::null_mut(), n_threadgroup: 0 };
    let text = match CStr::from_ptr(wgsl).to_str() {
        Ok(t) => t,
        Err(_) => { out.error = c("WGSL is not UTF-8".into()); return out; }
    };
    match std::panic::catch_unwind(|| translate(text, n_buffers)) {
        Ok(Ok((source, entry, workgroup, sizes, threadgroup))) => {
            out.msl = c(source);
            out.entry = c(entry);
            out.workgroup = workgroup;
            out.n_sizes = sizes.len() as u32;
            out.sizes = Box::into_raw(sizes.into_boxed_slice()) as *mut u32;
            out.n_threadgroup = threadgroup.len() as u32;
            out.threadgroup = Box::into_raw(threadgroup.into_boxed_slice()) as *mut u32;
        }
        Ok(Err(e)) => out.error = c(e),
        Err(_) => out.error = c("naga panicked".into()),
    }
    out
}

/// # Safety
/// `r` came from `wgdt_wgsl_to_msl` and is freed once.
#[no_mangle]
pub unsafe extern "C" fn wgdt_free(r: WgdtMsl) {
    for p in [r.msl, r.error, r.entry] {
        if !p.is_null() { drop(CString::from_raw(p)); }
    }
    for (p, n) in [(r.sizes, r.n_sizes), (r.threadgroup, r.n_threadgroup)] {
        if !p.is_null() { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n as usize))); }
    }
}

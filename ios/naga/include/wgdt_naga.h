// naga's WGSL-to-MSL translation for the iPhone app (ios/naga/src/lib.rs).
#include <stdint.h>

typedef struct {
  char *msl;       // the MSL source, or NULL on error
  char *error;     // the error message, or NULL
  char *entry;     // the entry point's name in the MSL
  uint32_t workgroup[3];
  uint32_t *sizes; // the bindings whose byte sizes the sizes buffer holds, in order
  uint32_t n_sizes;
  uint32_t *threadgroup; // bytes of each workgroup variable, for setThreadgroupMemoryLength(_:index:) in order
  uint32_t n_threadgroup;
} WgdtMsl;

// WGSL @group(0) @binding(i) -> [[buffer(i)]]; the buffer sizes (uint per entry of `sizes`) at [[buffer(n_buffers)]].
WgdtMsl wgdt_wgsl_to_msl(const char *wgsl, uint32_t n_buffers);
void wgdt_free(WgdtMsl result);

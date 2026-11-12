// A small key-value store in IndexedDB for the device agent (works in a worker, where localStorage doesn't): the
// runtime's matmulCache (runtime.js). Storage that is blocked or missing (private mode, Safari's tracking rules)
// gives a store that remembers nothing: get is null and set does nothing.

/** { get(key) -> value | null, set(key, value) }, both async; `opts.idb` replaces globalThis.indexedDB (tests). */
export function idbStore(dbName, storeName, opts = {}) {
  const idb = 'idb' in opts ? opts.idb : globalThis.indexedDB;
  let opened = null;
  const open = () => (opened ??= new Promise((resolve, reject) => {
    if (!idb) { reject(new Error('no IndexedDB')); return; }
    const req = idb.open(dbName, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(storeName);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
  const run = async (mode, fn) => {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, mode);
      const req = fn(tx.objectStore(storeName));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  };
  return {
    async get(key) { try { return (await run('readonly', (s) => s.get(key))) ?? null; } catch { return null; } },
    async set(key, value) { try { await run('readwrite', (s) => s.put(value, key)); } catch { /* not remembered */ } },
  };
}

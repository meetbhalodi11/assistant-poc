/**
 * Keeps the dropped files (model + pack) in IndexedDB so users drop them once.
 *
 * IndexedDB is used because it also works on plain http://<projector-ip>,
 * where browsers hide the newer storage APIs. Storage is per origin, so each
 * projector address keeps its own copy.
 */

const DB_NAME = 'projector-assistant';
const STORE = 'files';

export type FileSlot = 'model' | 'pack';

export interface StoredFile {
  name: string;
  size: number;
  savedAt: number;
  blob: Blob;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run<T>(
  mode: IDBTransactionMode,
  makeRequest: (store: IDBObjectStore) => IDBRequest,
): Promise<T> {
  const db = await openDb();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = makeRequest(tx.objectStore(STORE));
      let result: T;
      req.onsuccess = () => (result = req.result as T);
      tx.oncomplete = () => resolve(result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error ?? new Error('Storage transaction aborted'));
    });
  } finally {
    db.close();
  }
}

export const fileStore = {
  get(slot: FileSlot): Promise<StoredFile | undefined> {
    return run('readonly', (s) => s.get(slot));
  },
  async put(slot: FileSlot, file: File): Promise<StoredFile> {
    const record: StoredFile = { name: file.name, size: file.size, savedAt: Date.now(), blob: file };
    await run('readwrite', (s) => s.put(record, slot));
    return record;
  },
  async delete(slot: FileSlot): Promise<void> {
    await run('readwrite', (s) => s.delete(slot));
  },
  async clear(): Promise<void> {
    await run('readwrite', (s) => s.clear());
  },
};

/**
 * Minimal wllama StorageBackend backed by IndexedDB.
 *
 * wllama 4.0.0's constructor requires a storage backend the page supports;
 * its default needs navigator.storage, which is missing on http://<ip>.
 * This app loads models from Blobs with loadModel(), so wllama's own cache is
 * never used; this backend only satisfies the constructor.
 */
export class IndexedDbStorageBackend {
  private key = (k: string) => `wllama-cache:${k}`;
  isSupported(): boolean {
    return typeof indexedDB !== 'undefined';
  }
  async read(key: string): Promise<Blob | null> {
    const v = await run<unknown>('readonly', (s) => s.get(this.key(key)));
    return v instanceof Blob ? v : null;
  }
  async write(key: string, stream: ReadableStream, _hint?: unknown, offset = 0): Promise<void> {
    if (offset > 0) throw new Error('Offset writes are not supported');
    const blob = await new Response(stream).blob();
    await run('readwrite', (s) => s.put(blob, this.key(key)));
  }
  canWriteAt(): boolean {
    return false;
  }
  async getSize(key: string): Promise<number> {
    return (await this.read(key))?.size ?? -1;
  }
  async list(): Promise<{ key: string; size: number }[]> {
    return [];
  }
  async delete(key: string): Promise<void> {
    await run('readwrite', (s) => s.delete(this.key(key)));
  }
}

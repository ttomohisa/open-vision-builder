import type { Page } from '@playwright/test';

type StoredDraft = {
  revision: number;
  labels: string[];
  epochs: string;
  learningRate: string;
  imageHashes: string[];
};

// Observe a completed transaction independently of React's status text.
// Only return metadata to the test runner, never the image Blobs.
export function storedDraft(page: Page) {
  return page.evaluate(() => new Promise<StoredDraft | null>((resolve, reject) => {
    const request = indexedDB.open('open-vision-builder-classification-draft-v1', 1);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      const tx = db.transaction('drafts');
      const item = tx.objectStore('drafts').get('current');
      tx.oncomplete = () => {
        db.close();
        const record = item.result;
        if (!record) return resolve(null);
        const { revision, labels, epochs, learningRate, images } = record;
        resolve({
          revision, labels, epochs, learningRate,
          imageHashes: images.map((image: { sha256: string }) => image.sha256),
        });
      };
      tx.onabort = () => { db.close(); reject(tx.error); };
    };
  }));
}

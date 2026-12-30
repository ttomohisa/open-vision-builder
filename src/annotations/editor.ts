import { createTargetEncoder, MAX_BOXES, validBounds, type Annotation, type Rectangle } from './rectangles';

export interface Category { id: string; name: string }
export const MAX_CLASSES = 1000;
type Boxes = Annotation['boxes'];

export interface ImageWork extends Annotation {
  id: string;
  file: File;
  past: readonly Boxes[];
  future: readonly Boxes[];
}

export interface Project {
  classes: readonly Category[];
  images: readonly ImageWork[];
}

export function newImage(file: File): ImageWork {
  return { file, id: crypto.randomUUID(), boxes: [], past: [], future: [], review: 'unreviewed' };
}

export function replaceWork(project: Project, id: string, next: ImageWork): Project {
  return { ...project, images: project.images.map(image => image.id === id ? next : image) };
}

// Only box sets participate in undo. A review is a separate explicit decision:
// editing, undo and redo must never certify an image or turn it into a negative.
export function editBox(image: ImageWork, id: string, box: Rectangle | null): ImageWork {
  const current = image.boxes.find(item => item.id === id);
  if (box && (box.id !== id || !validBounds(box))) throw new Error('枠の座標かIDが不正です。');
  if (!current && !box) return image;
  if (current && box && current.classId === box.classId && current.x0 === box.x0 && current.x1 === box.x1
    && current.y0 === box.y0 && current.y1 === box.y1) return image;
  if (!current && image.boxes.length >= MAX_BOXES) throw new Error(`枠は1枚に${MAX_BOXES}個までです。`);
  const boxes = !box ? image.boxes.filter(item => item.id !== id)
    : current ? image.boxes.map(item => item.id === id ? box : item) : [...image.boxes, box];
  return { ...image, review: 'unreviewed', boxes, past: [...image.past, image.boxes], future: [] };
}

export function stepHistory(image: ImageWork, direction: 'past' | 'future'): ImageWork {
  const boxes = image[direction].at(-1);
  if (!boxes) return image;
  const other = direction === 'past' ? 'future' : 'past';
  return {
    ...image, review: 'unreviewed', boxes,
    [direction]: image[direction].slice(0, -1), [other]: [...image[other], image.boxes],
  };
}

export function reviewImage(image: ImageWork, classes: readonly Category[], review: 'complete' | 'empty'): ImageWork {
  const next = { ...image, review };
  createTargetEncoder(classes.map(item => item.id)).toDetectionTargets(next);
  return next;
}

export function categoryName(input: string): string {
  const name = input.trim().normalize('NFC');
  if (!name || name.length > 80 || /[\x00-\x1f\x7f]/.test(name)) {
    throw new Error('クラス名を制御文字を含まない1〜80文字で入力してください。');
  }
  return name;
}

export function saveCategory(project: Project, input: string, renameId?: string): Project {
  const name = categoryName(input);
  if (project.classes.some(item => item.id !== renameId && item.name === name)) {
    throw new Error('同じ名前のクラスがあります。');
  }
  if (renameId) {
    return { ...project, classes: project.classes.map(item => item.id === renameId ? { ...item, name } : item) };
  }
  if (project.classes.length >= MAX_CLASSES) throw new Error(`クラスは${MAX_CLASSES}件までです。`);
  // A newly requested object may occur on a previously reviewed image,
  // including one on which the old set of objects was absent.
  return {
    classes: [...project.classes, { id: crypto.randomUUID(), name }],
    images: project.images.map(image => ({ ...image, review: 'unreviewed' })),
  };
}

/** Prepare without applying. Count affected histories even if their last box was undone. */
export function planRemoval(project: Project, category: Category) {
  const classes = project.classes.filter(item => item.id !== category.id);
  let removed = 0, affected = 0, histories = 0, reopened = 0;
  const images = project.images.map(image => {
    const boxes = image.boxes.filter(box => box.classId !== category.id);
    const count = image.boxes.length - boxes.length;
    const staleHistory = [...image.past, ...image.future].some(set => set.some(box => box.classId === category.id));
    const clear = (count > 0 || staleHistory) && image.past.length + image.future.length > 0;
    const reopen = (count > 0 || !classes.length) && image.review !== 'unreviewed';
    if (count) { affected++; removed += count; }
    if (clear) histories++;
    if (reopen) reopened++;
    if (!count && !clear && !reopen) return image;
    return {
      ...image, boxes, review: reopen ? 'unreviewed' as const : image.review,
      past: clear ? [] : image.past, future: clear ? [] : image.future,
    };
  });
  return {
    project: { classes, images },
    message: `「${category.name}」を削除しますか？\n${affected}枚から${removed}個の枠を削除し、${reopened}枚を未確認に戻します。\nこのクラスに関係する${histories}枚の枠の操作履歴も消えます。この操作は取り消せません。`,
  };
}

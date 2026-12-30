const paths = {
  plus: 'M12 5v14M5 12h14',
  close: 'm6 6 12 12M18 6 6 18',
  previous: 'm15 5-7 7 7 7',
  next: 'm9 5 7 7-7 7',
  edit: 'm15 5 4 4M4 20l4-1L20 7a2.83 2.83 0 0 0-4-4L4 15l-1 6Z',
  trash: 'M4 6h16M9 6V3h6v3m-9 0 1 15h10l1-15m-8 4v7m4-7v7',
  image: 'M19 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h7M3 17l5-5 4 4 3-3 4 4M18 2v8m-4-4h8',
  stack: 'm12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
  play: 'M7 4.5 19 12 7 19.5Z',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  restore: 'M4 5v5h5m-5 0a8.5 8.5 0 1 1 1 7m7-10v5l3 2',
  settings: 'M3 7h4m4 0h10m-18 10h10m4 0h4M11 7a2 2 0 1 0-4 0 2 2 0 1 0 4 0Zm6 10a2 2 0 1 0-4 0 2 2 0 1 0 4 0Z',
  check: 'm5 12 4 4L19 6',
  shield: 'm12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Zm-4 9 3 3 5-6',
  folder: 'M3 18V6a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 10h18',
  zoom: 'M16 16l5 5M18 10.5a7.5 7.5 0 1 0-15 0 7.5 7.5 0 0 0 15 0Zm-11 0h7M10.5 7v7',
};

export function Icon({ kind }: { kind: keyof typeof paths }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[kind]} /></svg>;
}

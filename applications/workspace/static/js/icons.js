/* Inline SVG icons (16px grid, stroke-based, inherit currentColor). */

const svg = (paths, viewBox = "0 0 24 24") =>
  `<svg width="17" height="17" viewBox="${viewBox}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`;

export const icons = {
  chat: svg('<path d="M21 12a8 8 0 0 1-8 8H4l2.2-3.3A8 8 0 1 1 21 12z"/>'),
  agents: svg('<rect x="4" y="7" width="16" height="12" rx="3"/><circle cx="9" cy="13" r="1.2" fill="currentColor" stroke="none"/><circle cx="15" cy="13" r="1.2" fill="currentColor" stroke="none"/><path d="M12 7V4m-4 0h8"/>'),
  workflow: svg('<circle cx="5" cy="6" r="2.2"/><circle cx="19" cy="12" r="2.2"/><circle cx="5" cy="18" r="2.2"/><path d="M7 7l9.5 4M7 17l9.5-4"/>'),
  tasks: svg('<rect x="4" y="4" width="16" height="17" rx="2.5"/><path d="M8 9h8M8 13h8M8 17h5"/>'),
  plugins: svg('<path d="M9 3v5M15 3v5"/><path d="M7 8h10a1 1 0 0 1 1 1v3a6 6 0 0 1-6 6 6 6 0 0 1-6-6V9a1 1 0 0 1 1-1z"/><path d="M12 18v3"/>'),
  settings: svg('<circle cx="12" cy="12" r="3.2"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.5-2-3.4-2.3 1a7 7 0 0 0-2-1.2L14.2 3h-4l-.4 2.6a7 7 0 0 0-2 1.2l-2.3-1-2 3.4 2 1.5A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.5 2 3.4 2.3-1a7 7 0 0 0 2 1.2l.4 2.7h4l.4-2.7a7 7 0 0 0 2-1.2l2.3 1 2-3.4-2-1.5c.1-.4.1-.8.1-1.2z"/>'),
  plus: svg('<path d="M12 5v14M5 12h14"/>'),
  sun: svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"/>'),
  moon: svg('<path d="M21 13.5A8.5 8.5 0 1 1 10.5 3 7 7 0 0 0 21 13.5z"/>'),
  panel: svg('<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M15 4v16"/>'),
  menu: svg('<path d="M4 6h16M4 12h16M4 18h16"/>'),
  trash: svg('<path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13"/>'),
  edit: svg('<path d="M4 20h4L20 8l-4-4L4 16v4z"/>'),
  archive: svg('<rect x="3" y="4" width="18" height="5" rx="1"/><path d="M5 9v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9M10 13h4"/>'),
  send: svg('<path d="M4 12 20 4l-4 16-4.5-5.5L4 12z"/>'),
  stop: svg('<rect x="6" y="6" width="12" height="12" rx="2"/>'),
  copy: svg('<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a1 1 0 0 1 1-1h9"/>'),
  tool: svg('<path d="M14.5 6.5a4 4 0 0 0-5.6 5L4 16.4V20h3.6l4.9-4.9a4 4 0 0 0 5-5.6L14 13l-3-3 3.5-3.5z"/>'),
  play: svg('<path d="M7 4.5v15l13-7.5-13-7.5z"/>'),
  check: svg('<path d="M4 12.5 10 18 20 6"/>'),
  x: svg('<path d="M6 6l12 12M18 6 6 18"/>'),
  bolt: svg('<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/>'),
  folder: svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/>'),
  refresh: svg('<path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v4h-4"/>'),
  user: svg('<circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 5-5.5 8-5.5s6.5 1.5 8 5.5"/>'),
  clock: svg('<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2"/>'),
  input_node: svg('<path d="M4 12h16m0 0-4-4m4 4-4 4"/>'),
  branch: svg('<circle cx="6" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 6h4a2 2 0 0 1 2 2v2m0 4v2a2 2 0 0 1-2 2H8"/>'),
  transform: svg('<path d="M4 8h12m0 0-3-3m3 3-3 3M20 16H8m0 0 3-3m-3 3 3 3"/>'),
  hand: svg('<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12m0-6.5a1.5 1.5 0 0 1 3 0V12m0-4.5a1.5 1.5 0 0 1 3 0V13m-9 .5-2.2-2.2a1.6 1.6 0 0 0-2.3 2.3L11 20h6l2-6.5"/>'),
  file: svg('<path d="M6 3h8l4 4v14H6V3z"/><path d="M14 3v4h4"/>'),
};

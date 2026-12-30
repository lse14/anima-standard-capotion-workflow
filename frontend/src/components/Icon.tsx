const paths = {
  setup: "M3 7V5a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v2M3 9h18l-2 10H5z",
  caption: "M3 4h9l9 9-8 8-10-10z M8 8h.01 M8.8 8a.8.8 0 1 1-1.6 0 .8.8 0 1 1 1.6 0",
  classify: "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",
  replace: "M3 8h16l-4-4m6 12H5l4 4",
  ocr: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4M8 9h8m-4 0v7",
  nl: "M10 4H5a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h3v3l4-3h7a2 2 0 0 0 2-2v-5M17 2l1.4 4.6L23 8l-4.6 1.4L17 14l-1.4-4.6L11 8l4.6-1.4zM7 11h2m-2 4h6",
  count_review: "M4 5h6v6H4zM14 5h6v6h-6zM4 15h6v5H4zM14 17l2.3 2.3L21 14",
  dropout: "M3 6h9m4 0h5M3 12h4m4 0h10M3 18h11m4 0h3M12 4v4h4V4zM7 10v4h4v-4zM14 16v4h4v-4z",
  token_budget: "M3 18v-6a9 9 0 0 1 18 0v6zM12 14l5-6M7 9l-1-1m6 0V6m7 7h-2M5 13h2",
  export: "M12 3v12m-5-5 5 5 5-5M4 14v6h16v-6",
  precheck: "M8 5H5v16h14V5h-3M8 3h8v4H8zM8 14l3 3 5-6",
  workflow: "M3 4h7v6H3zM14 14h7v6h-7zM6 10v5a2 2 0 0 0 2 2h6M14 7h6m-3-3 3 3-3 3",
  failures: "M10.5 4a1.75 1.75 0 0 1 3 0l8 14a1.7 1.7 0 0 1-1.5 2.5H4A1.7 1.7 0 0 1 2.5 18zM12 9v4m0 3h.01",
  progress: "M2 12h5l3-8 4 16 3-8h5",
  history: "M3 4v6h6M3 10a9 9 0 1 1 1 7m8-10v5l4 2",
  cpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0m-9-4h.01M12 11v5",
  check: "M5 12l4 4L19 6",
  back: "M20 12H4m7-7-7 7 7 7",
  next: "M4 12h16m-7-7 7 7-7 7",
  pause: "M8 5v14m8-14v14",
  resume: "M7 4v16l12-8z",
  stop: "M5 5h14v14H5z",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
} as const;

export type IconName = keyof typeof paths;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return <svg aria-hidden="true" className="icon" width={size} height={size} viewBox="0 0 24 24"
    fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>;
}

export function BrandMark() {
  return <svg className="brand-mark" aria-hidden="true" width="38" height="38" viewBox="0 0 40 40">
    <rect width="40" height="40" rx="11" fill="#6865ed" />
    <path d="M7 26 17 9h5L12 26z" fill="white" />
    <path d="m17 26 6.5-11 7 11z" fill="#b2fff2" />
    <path d="m27 6 .9 3.1L31 10l-3.1.9L27 14l-.9-3.1L23 10l3.1-.9z" fill="white" />
    <path d="M9 30h22" stroke="#bbbaff" strokeWidth="2.5" strokeLinecap="round" />
  </svg>;
}

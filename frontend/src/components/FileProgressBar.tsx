import type { FileProgress } from "../taskProgress";

const count = new Intl.NumberFormat("en-US").format;

export function FileProgressBar({ progress, label, unit }: { progress?: FileProgress | null; label: string; unit: string }) {
  const total = progress?.total;
  const measured = progress && total && total > 0;
  const counts = progress && (measured ? `${count(progress.checked)} / ${count(total)}`
    : progress.checked > 0 ? count(progress.checked) : null);
  return <>
    {measured
      ? <progress aria-label={label} value={progress.checked} max={total} />
      : <progress aria-label={label} />}
    {counts && <div className="progress-counts"><span>{counts}</span><span>{unit}</span></div>}
  </>;
}

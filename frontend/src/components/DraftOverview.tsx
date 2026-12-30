import { formatLabel, translate, type UiLanguage } from "../i18n";
import { Icon } from "./Icon";

type DraftOverviewProps = {
  language: UiLanguage;
  source: string;
  fullCopy: boolean;
  outputMissing: boolean;
  format: string;
  enabled: number;
  total: number;
  checking: boolean;
  onChoose: (target: "source" | "output" | "precheck") => void;
};

// A self-contained illustration avoids reading or uploading a user image.
function DatasetArt() {
  return <svg className="dataset-art" aria-hidden="true" viewBox="0 0 160 100" fill="none">
    <ellipse cx="80" cy="87" rx="59" ry="5" fill="#e4e6fc" />
    <g transform="rotate(-12 65 50)">
      <rect x="24" y="20" width="80" height="58" rx="7" fill="#d4d6ff" stroke="#a09eea" strokeWidth="1.5" />
      <path d="m24 61 21-20 15 13 10-8 34 24v2q0 6-6 6H30q-6 0-6-6z" fill="#a5a7ed" />
    </g>
    <g transform="rotate(6 94 54)">
      <rect x="49" y="17" width="86" height="66" rx="9" fill="white" stroke="#7776da" strokeWidth="1.6" />
      <rect x="55" y="23" width="74" height="54" rx="5" fill="#e7ecff" />
      <circle cx="74" cy="38" r="7" fill="#ffb570" />
      <path d="m55 65 17-15 20 15 13 12H60q-5 0-5-5z" fill="#70c9bf" />
      <path d="m75 77 31-36 23 20v11q0 5-5 5z" fill="#6668dc" />
      <path d="m97 51 9-10 11 10-6-1-5 4-4-4z" fill="white" />
    </g>
    <path d="m34 8 2.2 6.8L43 17l-6.8 2.2L34 26l-2.2-6.8L25 17l6.8-2.2zM141 54l1.5 4.5L147 60l-4.5 1.5L141 66l-1.5-4.5L135 60l4.5-1.5z" fill="#6260dd" />
    <circle cx="17" cy="45" r="3" fill="#51b9a9" /><circle cx="132" cy="12" r="2" fill="#ffb570" />
  </svg>;
}

export function DraftOverview({ language, source, fullCopy, outputMissing, format, enabled, total, checking, onChoose }: DraftOverviewProps) {
  const t = (key: string) => translate(language, key);
  const target = !source ? "source" : outputMissing ? "output" : checking ? "source" : "precheck";
  return <div className="draft-overview">
    <div className="draft-source">
      <DatasetArt />
      <strong title={source}>{source ? source.split(/[\\/]/).filter(Boolean).pop() || source : t("noSource")}</strong>
    </div>
    <dl className="facts">
      <div><dt>{t("workMode")}</dt><dd>{t(fullCopy ? "fullCopy" : "inPlace")}</dd></div>
      <div><dt>{t("enabledModules")}</dt><dd>{enabled} / {total}</dd></div>
      <div><dt>{t("format")}</dt><dd>{formatLabel(language, format)}</dd></div>
    </dl>
    <button type="button" onClick={() => onChoose(target)}>
      {t(target === "precheck" ? "openChecks" : target === "output" ? "chooseOutput" : source ? "checkSettings" : "chooseDataset")}
      <Icon name={checking ? "back" : "next"} size={16} />
    </button>
  </div>;
}

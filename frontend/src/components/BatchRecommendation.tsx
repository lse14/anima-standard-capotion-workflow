import type { DeviceRecommendationResponse } from "../api";
import { moduleLabel, translate, type UiLanguage } from "../i18n";
import { Icon } from "./Icon";

type Props = {
  language: UiLanguage;
  device: DeviceRecommendationResponse | null;
  locked: boolean;
  pending: boolean;
  onRecommend: () => Promise<void>;
};

export function BatchRecommendation({ language, device, locked, pending, onRecommend }: Props) {
  const t = (key: string, values?: Record<string, string | number>) => translate(language, key, values);
  const vram = (bytes: number | null) => bytes == null ? "-" : (bytes / 1024 ** 3).toFixed(1) + " GB";
  return <section className="batch-recommendation" aria-busy={pending}>
    <div className="batch-recommendation-heading">
      <h3><Icon name="cpu" size={19} />{t("deviceTuning")}</h3>
      <button className="secondary" type="button" disabled={locked || pending} onClick={() => void onRecommend()}>
        {pending ? t("recommendationLoading") : t("recommendFromDevice")}
      </button>
    </div>
    {device && <>
      <p>{t("deviceRecommendationSummary", {
        cpu: device.cpuPhysicalCores,
        gpu: device.gpu.available ? (device.gpu.name ?? "available") : "CPU-only",
        free: vram(device.gpu.freeVramBytes),
        total: vram(device.gpu.totalVramBytes),
        baseline: device.baselineVersion,
      })}</p>
      <details>
        <summary>{t("batchSize")}</summary>
        <ul>{Object.entries(device.moduleBatchSize).map(([module, value]) => {
          const id = module === "countReview" ? "count_review" : module === "tokenBudget" ? "token_budget" : module;
          return <li key={module}>
            <span>{moduleLabel(language, id)}</span>
            <strong>{value}</strong><small>{device.reasons[module] ?? ""}</small>
          </li>;
        })}</ul>
      </details>
      {device.probeErrors.length > 0 && <small className="resource-warning">{device.probeErrors.join(", ")}</small>}
    </>}
  </section>;
}

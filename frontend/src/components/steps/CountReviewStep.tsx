import type { Draft } from "../../draft";
import type { StepFields } from "../../stepFields";
import { ToggleField } from "../FormField";
import { ModuleBatchField } from "../ModuleBatchField";

export type CountReviewStepProps = StepFields["common"] & ReturnType<StepFields["batch"]> & {
  draft: Pick<Draft, "countReview">;
  defaults: Pick<Draft, "countReview" | "moduleBatchSize">;
  onCountReviewChange: (patch: Partial<Draft["countReview"]>) => void;
  onOpenReview?: () => void;
};

export function CountReviewStep({
  draft, defaults, t, taskLocked, guidanceCopy, batchSize, batchRecommended, batchReason,
  onBatchSizeChange, onCountReviewChange, onOpenReview,
}: CountReviewStepProps) {
  return <>
    <div className="option-stack count-review-config">
      <ToggleField id="count-review-enabled" label={t("enableCountReview")} checked={draft.countReview.enabled}
        disabled={taskLocked} onChange={(enabled) => onCountReviewChange({ enabled })} copy={guidanceCopy}
        guidance={{ description: t("fieldHelp_countReviewEnabled"), defaultValue: defaults.countReview.enabled ? t("fieldEnabled") : t("fieldDisabled") }} />
      <ModuleBatchField id="count-review-batch-size" label={t("batchSize")} value={batchSize}
        defaultValue={defaults.moduleBatchSize.countReview} recommended={batchRecommended} recommendationReason={batchReason}
        minimum={1} maximum={500} disabled={taskLocked || !draft.countReview.enabled}
        t={t} guidanceCopy={guidanceCopy} onChange={onBatchSizeChange} />
      <p className="hint">{t("countReviewConfigHelp")}</p>
    </div>
    {onOpenReview
      ? <div className="count-review-launch"><p>{t("countReviewWorkbenchHelp")}</p><button type="button" onClick={onOpenReview}>{t("openCountReviewWorkbench")}</button></div>
      : <p className="review-empty">{t("countReviewUnavailableUntilTask")}</p>}
  </>;
}

import { useEffect, type Dispatch, type SetStateAction } from "react";
import type { ResourceCatalogResponse } from "../api";
import { E621_TAGGER_RESOURCE_ID, isPixaiTagger, patchDraftSection, replaceDraftValue, type Draft } from "../draft";
import type { StepFields } from "../stepFields";
import { resourceSelectable } from "./ResourcePicker";
import { CaptionStep } from "./steps/CaptionStep";
import { ClassifyStep } from "./steps/ClassifyStep";
import { ReplaceStep, type ReplaceStepProps } from "./steps/ReplaceStep";

// Presets and catalog refreshes also change the tagger while the user is on a different step.
export function useSelectedTagger(
  draft: Draft, catalog: ResourceCatalogResponse | null, setDraft: Dispatch<SetStateAction<Draft>>,
) {
  const selected = catalog?.resources.find((item) =>
    item.kind === "tagging-model" && item.resourceId === draft.caption.resourceId,
  );
  useEffect(() => {
    if (!isPixaiTagger(selected) || !draft.replace.enabled) return;
    setDraft((current) => current.replace.enabled && current.caption.resourceId === selected?.resourceId
      ? patchDraftSection(current, "replace", { enabled: false }) : current);
  }, [draft.replace.enabled, selected, setDraft]);
  return selected;
}

type Props = {
  step: "caption" | "classify" | "replace";
  draft: Draft;
  defaults: Draft;
  fields: StepFields;
  selectedTagger: ReturnType<typeof useSelectedTagger>;
  triggerInput: string;
  setTriggerInput: (value: string) => void;
  replaceIndex: ReplaceStepProps["replaceIndex"];
};

// Threshold modes carry mutually exclusive fields. Drop both when the mode or model changes.
function resetThresholds(caption: Draft["caption"], thresholdMode: Draft["caption"]["thresholdMode"]) {
  const { uniformThreshold, categoryThresholds, ...base } = caption;
  return { ...base, thresholdMode };
}

export function AnnotationSteps({
  step, draft, defaults, fields, selectedTagger, triggerInput, setTriggerInput, replaceIndex,
}: Props) {
  const { common, copy, edit, batch, patch, picker, pathPickerCopy, resourceFor } = fields;
  const rebuild = draft.overwriteMode === "rebuild";
  const pixai = isPixaiTagger(selectedTagger);
  if (step === "classify") return <ClassifyStep
    {...common} {...batch("classify")} {...picker("classification-index")}
    draft={draft} copy={copy} pathPickerCopy={pathPickerCopy} rebuild={rebuild}
    classifyEnabled={draft.classify.enabled}
    classificationResourceActive={draft.classify.enabled || draft.caption.enabled}
    onClassifyChange={patch("classify")}
    pixaiClassifyHint={pixai && resourceFor("classification-index", draft.classify.resourceId)?.profile !== "danbooru"}
  />;
  if (step === "replace") return <ReplaceStep
    {...common} {...batch("replace")} {...picker("replacement-index")}
    draft={draft} copy={copy} pathPickerCopy={pathPickerCopy} replaceIndex={replaceIndex} replacementLocked={pixai}
    onReplaceChange={patch("replace")}
    onIndexModeChange={(indexMode) => edit((current) => replaceDraftValue(current, "replace", indexMode === "bundled"
      ? { enabled: current.replace.enabled, indexMode, resourceId: fields.defaultReplacementIndex ?? "replace-e621-20260726-v2" }
      : { enabled: current.replace.enabled, indexMode, customIndexPath: current.replace.customIndexPath ?? "" }))}
  />;

  const selectTagger = (resourceId: string) => {
    const resource = resourceFor("tagging-model", resourceId);
    if (!resource || !resourceSelectable(resource)) return;
    edit((current) => {
      let next = replaceDraftValue(current, "caption", { ...resetThresholds(current.caption, "model_default"), resourceId });
      if (isPixaiTagger(resource)) {
        next = patchDraftSection(next, "replace", { enabled: false });
        if (resourceFor("classification-index", current.classify.resourceId)?.profile !== "danbooru") {
          next = patchDraftSection(next, "classify", { enabled: false });
        }
      } else if (resource.resourceId === E621_TAGGER_RESOURCE_ID) {
        next = patchDraftSection(next, "replace", { enabled: true });
        next = patchDraftSection(next, "classify", { enabled: true });
      }
      return next;
    });
  };
  const updateThresholdMode = (mode: Draft["caption"]["thresholdMode"]) => {
    const thresholds = selectedTagger?.defaultThresholds ?? {};
    edit((current) => {
      const base = resetThresholds(current.caption, mode);
      return replaceDraftValue(current, "caption",
        mode === "uniform" ? { ...base, uniformThreshold: thresholds.general ?? Object.values(thresholds)[0] ?? 0.5 }
        : mode === "per_category" ? { ...base, categoryThresholds: { ...thresholds } }
        : base);
    });
  };
  return <CaptionStep
    {...common} {...batch("caption")} {...picker("tagging-model")}
    draft={draft} defaults={defaults} rebuild={rebuild} copy={copy}
    selectedTagger={selectedTagger} triggerInput={triggerInput}
    onCaptionChange={patch("caption")} onCaptionFormatChange={patch("captionFormat")}
    onSelectTagger={selectTagger} onThresholdModeChange={updateThresholdMode}
    onInputTxtModeChange={(inputTxtMode) => edit((current) => patchDraftSection(current, "caption", {
      inputTxtMode, enabled: inputTxtMode === "nl" || current.caption.enabled, overwriteTxt: false,
    }))}
    onCategoryThresholdChange={(category, value) => edit((current) => patchDraftSection(current, "caption", {
      categoryThresholds: { ...current.caption.categoryThresholds, [category]: Number(value) },
    }))}
    onTriggerInputChange={(value) => {
      setTriggerInput(value);
      patch("captionFormat")({ triggerTerms: value.split(",").map((term) => term.trim()).filter(Boolean) });
    }}
  />;
}

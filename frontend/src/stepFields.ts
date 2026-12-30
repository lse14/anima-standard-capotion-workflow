import type { DeviceRecommendationResponse, ResourceCatalogResponse, ResourceKind } from "./api";
import { text } from "./appCopy";
import { makeFieldGuidanceCopy } from "./components/FormField";
import { patchDraftSection, replaceDraftValue, type Draft, type DraftSectionKey } from "./draft";
import type { UiLanguage } from "./i18n";

type Edit = (change: (current: Draft) => Draft) => void;
type FieldContext = {
  draft: Draft;
  taskLocked: boolean;
  language: UiLanguage;
  t: (key: string, values?: Record<string, string | number>) => string;
  catalog: ResourceCatalogResponse | null;
  resourcesLoading: boolean;
  resourceError: string | null;
  refreshResources: () => Promise<void>;
  recommendation: DeviceRecommendationResponse | null;
  edit: Edit;
};

// A form can request bindings for one module without knowing about the task or persistence.
export function createStepFields({
  draft, taskLocked, language, t, catalog, resourcesLoading, resourceError, refreshResources, recommendation, edit,
}: FieldContext) {
  const copy = text[language];
  const resourcePickerCopy = {
    loading: copy.resourceLoading,
    unavailable: copy.resourceUnavailable,
    refresh: copy.refreshResources,
    retry: t("retryResources"),
    details: copy.resourceDetails,
    version: copy.resourceVersion,
    id: copy.resourceId,
    status: copy.resourceStatus,
    distribution: copy.resourceDistribution,
    ready: copy.resourceReady,
    notInstalled: copy.resourceNotInstalled,
    incompatible: copy.resourceIncompatible,
    localOnly: copy.resourceLocalOnly,
    bundled: copy.resourceBundled,
    source: copy.resourceSource,
    license: copy.resourceLicense,
    adjustable: copy.resourceAdjustable,
    excluded: copy.resourceExcluded,
    manualInstall: copy.resourceManualInstall,
    downloadUrl: copy.resourceDownloadUrl,
    installDirectory: copy.resourceInstallDirectory,
    requiredFiles: copy.resourceRequiredFiles,
    installHint: copy.resourceInstallHint,
    defaultSuffix: copy.defaultResource,
    invalid: copy.invalidResources,
  };
  const pathPickerCopy = {
    selectLabel: t("selectPath"),
    selectingLabel: t("selectingPath"),
    busyMessage: t("pathPickerBusy"),
    unavailableMessage: t("pathPickerUnavailable"),
    failedMessage: t("pathPickerFailed"),
  };

  const patch = <K extends DraftSectionKey>(key: K) => (change: Partial<Draft[K]>) =>
    edit((current) => patchDraftSection(current, key, change));
  const setValue = <K extends keyof Draft>(key: K) => (value: Draft[K]) =>
    edit((current) => replaceDraftValue(current, key, value));
  const resourceFor = (kind: ResourceKind, id: string | undefined) => catalog?.resources.find(
    (item) => item.kind === kind && item.resourceId === id,
  );
  const picker = (kind: ResourceKind) => ({
    language, resourcesLoading, resourceError, resourcePickerCopy,
    resources: catalog?.resources.filter((item) => item.kind === kind) ?? [],
    invalidResourceCount: catalog?.invalidResources.length ?? 0,
    onRefreshResources: () => void refreshResources(),
  });
  const batch = (name: keyof Draft["moduleBatchSize"]) => ({
    batchSize: draft.moduleBatchSize[name],
    batchRecommended: recommendation?.moduleBatchSize[name],
    batchReason: recommendation?.reasons[name],
    onBatchSizeChange: (value: number) => edit((current) => ({
      ...current, moduleBatchSize: { ...current.moduleBatchSize, [name]: value },
    })),
  });
  return {
    common: { t, taskLocked, guidanceCopy: makeFieldGuidanceCopy(t) },
    copy, pathPickerCopy, resourceFor, picker, batch, patch, setValue, edit,
    defaultReplacementIndex: catalog?.defaults.replacementIndex,
  };
}

export type StepFields = ReturnType<typeof createStepFields>;

export function policyEdits(edit: Edit) {
  const update = <K extends "artist" | "quality" | "appearanceNl">(section: K) =>
    (patch: Partial<Draft["dropout"][K]>) => edit((current) => patchDraftSection(current, "dropout", {
      [section]: { ...current.dropout[section], ...patch },
    }));
  return {
    onArtistChange: update("artist"),
    onQualityChange: update("quality"),
    onAppearanceNlChange: update("appearanceNl"),
    onAppearanceProbabilityChange: (
      group: "solo" | "nonSolo" | "unknown", key: "dropNl" | "dropAppearance", value: string,
    ) => edit((current) => {
      const { appearanceNl } = current.dropout;
      return patchDraftSection(current, "dropout", {
        appearanceNl: { ...appearanceNl, [group]: { ...appearanceNl[group], [key]: Number(value) } },
      });
    }),
  };
}

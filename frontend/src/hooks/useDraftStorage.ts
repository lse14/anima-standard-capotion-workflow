import { useEffect, useState } from "react";
import {
  annotationPresetStorageKey, applyAnnotationPreset, createAnnotationPreset, draftStorageKey, isDraft,
  isOcrExecutionRequest, loadAnnotationPresets, saveAnnotationPresets, saveDraftState,
  type AnnotationPreset, type DraftPersistenceState,
} from "../draftPersistence";
import type { Translate } from "./useTaskActions";

function useDraftSave({ draft, ocrExecution }: DraftPersistenceState) {
  const [warning, setWarning] = useState<string | null>(null);
  useEffect(() => {
    let pending = true;
    const flush = () => {
      if (!pending) return;
      pending = false;
      if (!isDraft(draft) || !isOcrExecutionRequest(ocrExecution)) setWarning("invalidDraftValues");
      else setWarning(saveDraftState({ draft, ocrExecution }) ? null : "draftStorageUnavailable");
    };
    const changed = (event: StorageEvent) => {
      if (event.key !== draftStorageKey && event.key !== null) return;
      // Leave the form alone, but never flush a stale copy on window close.
      pending = false;
      setWarning("draftChangedElsewhere");
    };
    const timer = window.setTimeout(flush, 300);
    window.addEventListener("beforeunload", flush);
    window.addEventListener("pagehide", flush);
    window.addEventListener("storage", changed);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("beforeunload", flush);
      window.removeEventListener("pagehide", flush);
      window.removeEventListener("storage", changed);
    };
  }, [draft, ocrExecution]);
  return warning;
}

const byName = (items: AnnotationPreset[], name: string) =>
  items.find(item => item.name.trim().toLowerCase() === name.toLowerCase());

export function useDraftStorage(
  state: DraftPersistenceState, apply: (next: DraftPersistenceState) => void, t: Translate,
) {
  const draftWarning = useDraftSave(state);
  const [presets, setPresets] = useState(loadAnnotationPresets);
  const [selectedPresetId, setSelected] = useState("");
  const [presetName, setName] = useState("");
  const [warning, setWarning] = useState<string | null>(null);
  const select = (preset?: AnnotationPreset) => {
    setSelected(preset?.presetId ?? "");
    setName(preset?.name ?? "");
    setWarning(null);
  };

  useEffect(() => {
    const changed = (event: StorageEvent) => {
      if (event.key !== annotationPresetStorageKey && event.key !== null) return;
      const next = loadAnnotationPresets();
      setPresets(next);
      setSelected(current => next.some(item => item.presetId === current) ? current : "");
    };
    window.addEventListener("storage", changed);
    return () => window.removeEventListener("storage", changed);
  }, []);

  const onPresetSelect = (id: string) => {
    if (!id) return select();
    const preset = presets.find(item => item.presetId === id);
    if (!preset) return;
    const draft = applyAnnotationPreset(preset, state.draft);
    if (draft === state.draft) return setWarning("invalidDraftValues");
    apply({ draft, ocrExecution: preset.ocrExecution });
    select(preset);
  };

  const store = (items: AnnotationPreset[], selected?: AnnotationPreset) => {
    if (!saveAnnotationPresets(items)) return setWarning("presetStorageUnavailable");
    setPresets(items);
    select(selected);
  };

  const onSavePreset = () => {
    const name = presetName.trim();
    if (!name) return;
    const existing = byName(loadAnnotationPresets(), name);
    const preset = createAnnotationPreset(name, state.draft, state.ocrExecution, undefined, existing?.presetId);
    if (!preset) return setWarning("invalidDraftValues");
    if (existing && !window.confirm(t("confirmOverwriteTaskPreset", { name }))) return;
    // Refresh after confirmation. Preserve unrelated edits made in another tab.
    const latest = loadAnnotationPresets();
    if (JSON.stringify(existing) !== JSON.stringify(byName(latest, name))) return setWarning("presetsChangedElsewhere");
    if (!existing && latest.length >= 100) return setWarning("presetLimit");
    store(existing ? latest.map(item => item.presetId === existing.presetId ? preset : item) : [...latest, preset], preset);
  };

  const onDeletePreset = () => {
    const selected = presets.find(item => item.presetId === selectedPresetId);
    if (!selected || !window.confirm(t("confirmDeleteTaskPreset", { name: selected.name }))) return;
    const latest = loadAnnotationPresets();
    if (JSON.stringify(selected) !== JSON.stringify(latest.find(item => item.presetId === selectedPresetId))) {
      setPresets(latest);
      select();
      return setWarning("presetsChangedElsewhere");
    }
    store(latest.filter(item => item.presetId !== selectedPresetId));
  };

  const message = warning ?? draftWarning;
  return {
    resetPreset: () => select(),
    presetFields: {
      presets, selectedPresetId, presetName, persistenceWarning: message ? t(message) : null,
      onPresetSelect, onPresetNameChange: (value: string) => { setName(value); setWarning(null); },
      onSavePreset, onDeletePreset,
    },
  };
}

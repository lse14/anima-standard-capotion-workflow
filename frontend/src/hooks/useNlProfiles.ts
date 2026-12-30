import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import {
  ApiError, copyNlProfile, deleteNlProfile, deleteNlSecret, listNlProfiles, saveNlProfile,
  setNlProfileDefault, updateRunningNlApiConfig, type NlProfile,
} from "../api";
import { patchDraftSection, type Draft, type NlApiPolicyDraft } from "../draft";
import type { JobMonitorState } from "./useJobMonitor";
import type { TaskActions, Translate } from "./useTaskActions";

import {
  budgetText, emptyProfile, taskConnection, validCredential, validProfileId, withCredential, type RuntimeForm,
} from "../nlConnections";

export function useNlProfiles(
  { jobId, snapshot, snapshotError, refreshSnapshot }: JobMonitorState,
  { isActionPending, runAction, setActionError, taskBusy }: TaskActions,
  draft: Draft, setDraft: Dispatch<SetStateAction<Draft>>, invalidate: () => void, t: Translate,
) {
  const [profiles, setProfiles] = useState<NlProfile[]>([]);
  const [defaultProfileId, setDefaultProfileId] = useState<string | null>(null);
  const [local, setLocal] = useState<NlProfile>(emptyProfile);
  const [localBudget, setLocalBudget] = useState(() => budgetText(draft.nl.apiPolicy));
  const [edited, setEdited] = useState<RuntimeForm | null>(null);
  const [diagnosticResetToken, setReset] = useState(0);
  const [transient, setTransient] = useState<{ scope: string; value: string } | null>(null);
  const loadId = useRef(0);
  const runtime = taskConnection(snapshot, profiles);
  const form = runtime && (edited?.scope === runtime.scope ? edited : runtime);
  const profile = form?.profile ?? local;
  const policy = form?.policy ?? draft.nl.apiPolicy;
  const attemptBudget = form?.budget ?? localBudget;
  const scope = JSON.stringify([jobId, runtime?.scope, profile.profileId]);
  const secret = transient?.scope === scope ? transient.value : "";
  const reset = () => { setTransient(null); setReset(n => n + 1); };
  useEffect(() => { reset(); setEdited(null); }, [jobId, runtime?.scope]);

  const selectLocal = (next: NlProfile) => {
    setLocal(next);
    setDraft(current => current.nl.apiProfileId === next.profileId ? current
      : patchDraftSection(current, "nl", { apiProfileId: next.profileId }));
  };
  const resetDraft = (nl: Draft["nl"]) => {
    setLocal(profiles.find(p => p.profileId === nl.apiProfileId)
      ?? { ...emptyProfile, profileId: nl.apiProfileId, name: nl.apiProfileId });
    setLocalBudget(budgetText(nl.apiPolicy));
    reset();
  };
  const refresh = async (preferred?: string) => {
    const generation = ++loadId.current;
    try {
      const response = await listNlProfiles();
      if (generation !== loadId.current) return;
      const next = response.profiles;
      setProfiles(next);
      setDefaultProfileId(response.defaultProfileId);
      if (preferred === undefined) return;
      const selected = next.find(item => item.profileId === preferred)
        ?? next.find(item => item.profileId === response.defaultProfileId)
        ?? next.find(item => item.profileId === "default") ?? next[0];
      if (selected) selectLocal(selected);
    } catch (error) {
      if (generation === loadId.current) setActionError(error instanceof Error ? error.message : t("profileRequestFailed"));
    }
  };
  useEffect(() => {
    void refresh(draft.nl.apiProfileId);
    return () => { loadId.current += 1; };
  }, []);

  const changePolicy = (next: NlApiPolicyDraft, budget = attemptBudget) => {
    if (form) { setEdited({ ...form, policy: next, budget }); return; }
    invalidate();
    setLocalBudget(budget);
    setDraft(current => patchDraftSection(current, "nl", { apiPolicy: next }));
  };
  const onProfileSelect = (id: string) => {
    const next = profiles.find(item => item.profileId === id);
    if (!next) return;
    reset();
    if (form) setEdited({ ...form, profile: next });
    else { invalidate(); selectLocal(next); }
  };
  const save = () => void runAction("profile_save", async () => {
    try {
      const result = await withCredential("profile", local, secret, reference => saveNlProfile({
        ...local, revision: local.revision ?? 0, credentialRef: reference, systemPrompt: draft.nl.systemPrompt,
      }));
      invalidate();
      selectLocal(result);
      reset();
      await refresh(result.profileId);
    } catch (error) {
      if (error instanceof ApiError && error.message === "profile_revision_conflict") {
        await refresh();
        throw new Error(t("profileChanged"));
      }
      throw error;
    }
  }, t("profileSaveFailed"));

  const apply = () => {
    if (!form || !snapshot || taskBusy || snapshotError || !profile.profileId) return;
    if (attemptBudget !== "" && (!/^[1-9]\d*$/.test(attemptBudget) || Number(attemptBudget) > 10_000_000)) {
      setActionError(t("invalidHttpBudget"));
      return;
    }
    if (!window.confirm(t("confirmRuntime", { profile: profile.profileId, model: profile.model }))) return;
    void runAction("runtime_api_update", async () => {
      try {
        await withCredential("runtime", profile, secret, reference => updateRunningNlApiConfig(jobId, {
          expectedTaskRevision: snapshot.job.apiConfigRevision ?? 0, expectedProfileRevision: profile.revision ?? 1,
          profileId: profile.profileId, protocol: profile.protocol ?? "openai_chat_completions",
          providerLabel: profile.providerLabel ?? "gemini-relay", endpoint: profile.endpoint,
          model: profile.model, backupModel: profile.backupModel, credentialRef: reference,
          jsonMode: profile.jsonMode ?? "prompt_only", policy,
        }));
      } finally {
        await Promise.all([refresh(), refreshSnapshot(jobId, true)]);
      }
      reset();
      setEdited(null);
    }, t("runtimeApiUpdateFailed"));
  };

  const pending = ["profile_save", "profile_copy", "profile_default", "profile_delete",
    "credential_delete", "runtime_api_update"] as const;
  const profileBusy = pending.some(isActionPending);
  return { resetDraft, profileBusy, bindings: {
    profile, profiles, defaultProfileId, secret, diagnosticResetToken, attemptBudget,
    draft: form ? { nl: { ...draft.nl, apiPolicy: policy } } : draft,
    profileSavePending: profileBusy, credentialDeletePending: isActionPending("credential_delete"),
    runtimeEditable: Boolean(form), runtimeTaskRevision: snapshot?.job.apiConfigRevision ?? 0,
    runtimePending: Boolean(snapshot?.job.apiRuntimePending),
    runtimeBlocked: Boolean(form && (taskBusy || snapshotError)),
    onProfileSelect, onSaveProfile: save, onApplyRuntime: apply,
    onProfileChange: (patch: Partial<NlProfile>) => {
      if (form) setEdited({ ...form, profile: { ...profile, ...patch } });
      else setLocal(current => ({ ...current, ...patch }));
    },
    onSecretChange: (value: string) => setTransient(value ? { scope, value } : null),
    onApiPolicyChange: (patch: Partial<NlApiPolicyDraft>) => changePolicy({ ...policy, ...patch }),
    onRequestsPerMinuteChange: (value: string) => changePolicy({ ...policy,
      maxRequestsPerMinute: Math.min(100_000, Math.max(1, Math.round(Number(value)) || 60)) }),
    onUnlimitedRpmChange: (enabled: boolean) => {
      if (!enabled || window.confirm(t("confirmUnlimitedRpm")))
        changePolicy({ ...policy, maxRequestsPerMinute: enabled ? "unlimited" : 60 });
    },
    onAttemptBudgetChange: (value: string) => {
      const { maxHttpAttempts: _unused, ...rest } = policy;
      changePolicy(/^[1-9]\d*$/.test(value) ? { ...rest, maxHttpAttempts: Number(value) } : rest, value);
    },
    onSetDefault: () => void runAction("profile_default", async () => {
      await setNlProfileDefault(profile.profileId, profile.revision);
      await refresh(profile.profileId);
    }, t("profileSaveFailed")),
    onCopyProfile: () => {
      const targetId = window.prompt(t("copyProfileId"), profile.profileId + "-copy")?.trim();
      if (targetId === undefined) return;
      if (!validProfileId(targetId)) return setActionError(t("profileIdInvalid"));
      if (profiles.some(item => item.profileId === targetId)) return setActionError(t("profileIdTaken"));
      void runAction("profile_copy", async () => {
        try {
          const copied = await copyNlProfile(profile.profileId, targetId);
          invalidate(); reset();
          await refresh(copied.profileId);
        } catch (error) {
          if (error instanceof ApiError && error.message === "profile_already_exists") {
            await refresh();
            throw new Error(t("profileIdTaken"));
          }
          throw error;
        }
      }, t("profileSaveFailed"));
    },
    onDeleteProfile: () => {
      if (window.confirm(t("confirmDeleteProfile", { name: profile.name ?? profile.profileId })))
        void runAction("profile_delete", async () => {
          await deleteNlProfile(profile.profileId);
          invalidate(); reset();
          await refresh(draft.nl.apiProfileId);
        }, t("profileDeleteFailed"));
    },
    onClearSecret: () => {
      const reference = profile.apiCredentialRef;
      if (profileBusy || !profile.hasCredential || !validCredential(reference)) return;
      const affected = profiles.filter(item => item.apiCredentialRef.toLowerCase() === reference.toLowerCase());
      const names = affected.map(item => item.profileId).join(", ") || profile.profileId;
      if (!window.confirm(t("confirmClearKey", { names }))) return;
      void runAction("credential_delete", async () => {
        await deleteNlSecret(reference);
        invalidate(); reset();
        setLocal(current => ({ ...current, hasCredential: false }));
        await refresh(profile.profileId);
      });
    },
  } };
}

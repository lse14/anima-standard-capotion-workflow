import { ApiError, deleteNlSecret, saveNlSecret, type JobSnapshot, type NlProfile } from "./api";
import type { Draft, NlApiPolicyDraft } from "./draft";

export const emptyProfile: NlProfile = {
  profileId: "default", name: "default", endpoint: "", model: "", backupModel: null, apiCredentialRef: "",
  systemPrompt: "", apiPolicy: { maxRequestsPerMinute: 60 }, hasCredential: false,
};

export const validProfileId = (id: string) => /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(id);

export function validCredential(reference: string): boolean {
  return /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(reference)
    && !/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(reference);
}

// Frozen jobs and copied profiles may still point to the old DPAPI record.
export async function withCredential<T>(
  scope: "profile" | "runtime", profile: NlProfile, secret: string,
  publish: (reference: string) => Promise<T>,
): Promise<T> {
  const previous = profile.apiCredentialRef;
  if (!secret && validCredential(previous)) return publish(previous);
  const reference = "nl-" + scope + "-" + crypto.randomUUID();
  if (secret) await saveNlSecret(reference, secret);
  try {
    return await publish(reference);
  } catch (error) {
    // An interrupted response or server failure can follow a successful publication.
    if (secret && error instanceof ApiError && [400, 404, 409, 422].includes(error.status)) {
      try { await deleteNlSecret(reference); } catch { /* Keep the original rejection visible. */ }
    }
    throw error;
  }
}

export type RuntimeForm = { scope: string; profile: NlProfile; policy: NlApiPolicyDraft; budget: string };
export const budgetText = (policy: NlApiPolicyDraft) => policy.maxHttpAttempts?.toString() ?? "";

export function taskConnection(snapshot: JobSnapshot | null, profiles: NlProfile[]): RuntimeForm | null {
  if (!snapshot || !["running", "paused", "reviewing", "preparing_workspace"].includes(snapshot.job.status)) return null;
  const { job, modules } = snapshot;
  const status = modules.find(item => item.module_id === "nl")?.status;
  if (status && ["completed", "completed_with_issues", "skipped", "failed"].includes(status)) return null;
  const nl = job.frozenConfig?.nl as Partial<Draft["nl"]> | undefined;
  const connection = job.apiRuntimePending ?? job.apiRuntime;
  if (!connection || nl?.enabled === false || nl?.apiEnabled === false) return null;
  const revision = job.apiConfigRevision ?? 0;
  const target = connection.profileId ?? (revision === 0 ? nl?.apiProfileId : undefined);
  const matching = profiles.filter(item => item.apiCredentialRef === connection.credentialRef
    && (item.revision === undefined || item.revision === connection.revision)
    && (target === undefined || item.profileId === target));
  // A missing, changed or ambiguous connection needs an explicit selection.
  const saved = matching.length === 1 ? matching[0] : null;
  const profile: NlProfile = {
    ...(saved ?? { ...emptyProfile, profileId: "", name: "" }),
    endpoint: connection.endpoint, model: connection.model, backupModel: connection.backupModel,
    providerLabel: connection.providerLabel, apiCredentialRef: connection.credentialRef,
    jsonMode: connection.jsonMode === "json_object" ? "json_object" : "prompt_only",
  };
  const settings = { ...nl?.apiPolicy, ...(revision > 0 ? connection.policy : {}) };
  const rpm = settings.maxRequestsPerMinute;
  const policy: NlApiPolicyDraft = {
    maxRequestsPerMinute: rpm === "unlimited" || typeof rpm === "number" ? rpm : 60,
    backupEnabled: settings.backupEnabled === true,
    ...(typeof settings.maxHttpAttempts === "number" && { maxHttpAttempts: settings.maxHttpAttempts }),
  };
  return { scope: job.jobId + "/" + revision, profile, policy, budget: budgetText(policy) };
}

// Keep the policy shared by the task monitor and repair children in one place.
export function isCompletedJob(status: string): boolean {
  return status === "succeeded" || status === "succeeded_with_issues";
}

export function canDiscardJob(status: string): boolean {
  return ["draft", "ready", "interrupted", "reviewing", "cancelled_recoverable", "failed"].includes(status);
}

export function canTerminateJob(status: string): boolean {
  return ["preparing_workspace", "running", "paused", "reviewing", "exporting"].includes(status);
}

export function canRecoverJob(status: string): boolean {
  return status === "interrupted" || status === "cancelled_recoverable";
}

export function canWriteManualNl(status: string): boolean {
  return ["reviewing", "failed", "succeeded"].includes(status);
}

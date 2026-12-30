import type { PipelineModuleId, ResourceCatalogResponse, ResourceEntry, ResourceKind } from "./api";
import type { Draft } from "./draft";

type MissingResource = { module: PipelineModuleId; item?: ResourceEntry; id?: string };

export function missingResources(input: Draft, catalog: ResourceCatalogResponse | null): MissingResource[] {
  if (!catalog) return [];
  const missing: MissingResource[] = [];
  function check(module: PipelineModuleId, kind: ResourceKind, id?: string) {
    const item = catalog?.resources.find(resource => resource.kind === kind && resource.resourceId === id);
    // The tagger may be compared with the catalog default instead of the
    // selected dictionary. Preflight verifies the actual combination.
    if (!item?.available || (kind !== "tagging-model" && ["incompatible", "unavailable"].includes(item.compatibility.status))) {
      missing.push({ module, item, id });
    }
  }
  check("caption", "tagging-model", input.caption.resourceId);
  if (input.classify.indexMode === "bundled") check("classify", "classification-index", input.classify.resourceId);
  else if (!input.classify.customResourcePath?.trim()) missing.push({ module: "classify" });
  if (input.replace.indexMode === "bundled") check("replace", "replacement-index", input.replace.resourceId);
  else if (!input.replace.customIndexPath?.trim()) missing.push({ module: "replace" });
  if (input.ocr.enabled) check("ocr", "ocr-model", input.ocr.resourceId);
  if (input.dropout.enabled && input.dropout.quality.enabled) check("dropout", "dropout-model", input.dropout.quality.resourceId);
  if (input.tokenBudget.enabled) check("token_budget", "tokenizer", input.tokenBudget.resourceId);
  return missing;
}

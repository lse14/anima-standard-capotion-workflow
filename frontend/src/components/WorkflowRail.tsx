import { useEffect, useRef } from "react";
import { Icon, type IconName } from "./Icon";

export type WorkflowRailStep = {
  id: IconName;
  title: string;
  label: string;
  moduleNumber: number | null;
  isSetup: boolean;
  complete: boolean;
  running: boolean;
};

export type WorkflowRailProps = {
  flow: string;
  visibleStepIndex: number;
  steps: WorkflowRailStep[];
  onSelect: (index: number) => void;
};

export function WorkflowRail({ flow, visibleStepIndex, steps, onSelect }: WorkflowRailProps) {
  const current = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const button = current.current;
    const rail = button?.parentElement;
    if (!button || !rail) return;
    if (rail.scrollWidth > rail.clientWidth) {
      rail.scrollLeft = button.offsetLeft - Math.max(0, (rail.clientWidth - button.offsetWidth) / 2);
    } else if (button.offsetTop < rail.scrollTop || button.offsetTop + button.offsetHeight > rail.scrollTop + rail.clientHeight) {
      rail.scrollTop = button.offsetTop - (rail.clientHeight - button.offsetHeight) / 2;
    }
  }, [visibleStepIndex]);
  return <nav className="workflow-rail" aria-label={flow}>
    <div className="rail-heading"><span>{flow}</span><strong>{visibleStepIndex + 1} / {steps.length}</strong></div>
    {steps.map((step, index) => <button
      key={step.id}
      ref={index === visibleStepIndex ? current : undefined}
      aria-current={index === visibleStepIndex ? "step" : undefined}
      type="button"
      className={`step-nav ${index === visibleStepIndex ? "active" : ""} ${index < visibleStepIndex ? "visited" : ""}`}
      aria-label={`${step.moduleNumber === null ? "" : `${step.moduleNumber} `}${step.title} ${step.label}`}
      onClick={() => onSelect(index)}
    >
      <Icon name={step.id} />
      <strong>{step.title}</strong>
      <span aria-hidden="true" title={step.label} className={`step-index ${step.isSetup ? "setup-index" : ""}`}>
        {step.running ? <span className="rail-running" /> : step.complete ? <Icon name="check" size={16} /> : step.moduleNumber?.toString().padStart(2, "0")}
      </span>
    </button>)}
  </nav>;
}

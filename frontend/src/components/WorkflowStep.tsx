import type { ReactNode } from "react";
import { Icon, type IconName } from "./Icon";

type WorkflowStepProps = {
  step: { id: IconName; title: string; guide: readonly string[] };
  copy: { back: string; next: string; details: string; input: string; output: string; effect: string };
  context: string;
  badge?: ReactNode;
  error: string | null;
  back?: () => void;
  next?: () => void;
  children: ReactNode;
};

export function WorkflowStep({ step, copy, context, badge, error, back, next, children }: WorkflowStepProps) {
  return <section className="step-panel" aria-labelledby="step-title">
    <div className="step-heading">
      <div className="step-title">
        <span className="step-symbol"><Icon name={step.id} size={24} /></span>
        <div><p className="eyebrow">{context}</p><h2 id="step-title" tabIndex={-1}>{step.title}</h2></div>
      </div>
      {badge}
    </div>
    <div className="step-description">
      <p>{step.guide[0]}</p>
      <details className="module-guide" key={step.id}>
        <summary><Icon name="info" size={16} />{copy.details}</summary>
        <dl>{[copy.input, copy.output, copy.effect].map((label, index) =>
          <div key={index}><dt>{label}</dt><dd>{step.guide[index + 1]}</dd></div>)}</dl>
      </details>
    </div>
    {error && <div className="action-feedback" aria-live="assertive"><p role="alert">{error}</p></div>}
    <div className="step-content">{children}</div>
    <div className="wizard-controls">
      <button className="secondary" type="button" disabled={!back} onClick={back}><Icon name="back" size={16} />{copy.back}</button>
      <button type="button" disabled={!next} onClick={next}>{copy.next}<Icon name="next" size={16} /></button>
    </div>
  </section>;
}

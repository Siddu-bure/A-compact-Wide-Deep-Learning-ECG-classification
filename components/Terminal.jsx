import CopyButton from "@/components/CopyButton";

export default function Terminal({ steps }) {
  return (
    <div className="terminal">
      <div className="terminal-bar">
        <i />
        <i />
        <i />
        <span>ecg-widetransformer — bash</span>
      </div>
      {steps.map((s, i) => (
        <div className="step-block" key={i}>
          <div className="step-line">
            <span className="prompt">$</span>
            <code>{s.cmd}</code>
            <CopyButton text={s.cmd} label="copy" />
          </div>
          {s.note && <div className="step-note">{s.note}</div>}
        </div>
      ))}
    </div>
  );
}

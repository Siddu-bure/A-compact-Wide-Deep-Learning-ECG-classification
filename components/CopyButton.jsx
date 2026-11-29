"use client";

import { useState } from "react";

export default function CopyButton({ text, label = "copy", className = "copy" }) {
  const [done, setDone] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const el = document.createElement("textarea");
      el.value = text;
      document.body.appendChild(el);
      el.select();
      document.execCommand("copy");
      document.body.removeChild(el);
    }
    setDone(true);
    setTimeout(() => setDone(false), 1400);
  };

  return (
    <button type="button" className={className} onClick={copy} aria-label={`Copy ${label}`}>
      {done ? "copied" : label}
    </button>
  );
}

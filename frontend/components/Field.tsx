import type React from 'react';

/** One labelled field with its error line under it (shown only after a failed submit). */
export default function Field({ id, label, error, invalid, ...input }: {
  id: string;
  label: string;
  error: string;
  invalid: boolean;
} & React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div className="ds-field">
      <label htmlFor={id}>{label}</label>
      <input id={id} aria-invalid={invalid} aria-describedby={`${id}-err`} {...input} />
      <p className="field__error" id={`${id}-err`} hidden={!invalid}>{error}</p>
    </div>
  );
}

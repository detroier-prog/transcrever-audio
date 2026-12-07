import type { ReactNode } from "react";
import type { Person } from "@/lib/ata";

export const inputClass =
  "h-10 w-full rounded-xl border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground/70 focus:outline-none focus-visible:ring-4 focus-visible:ring-ring/30";

export function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{title}</h3>
      <div className="grid gap-3 sm:grid-cols-2">{children}</div>
    </div>
  );
}

export function Field({
  label,
  hint,
  className = "",
  children,
}: {
  label: string;
  hint?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <label className={`block min-w-0 ${className}`}>
      <span className="mb-1 block text-xs text-muted-foreground">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted-foreground">{hint}</span>}
    </label>
  );
}

export function PeopleEditor({
  title,
  people,
  roles,
  listId,
  addLabel,
  onChange,
}: {
  title: string;
  people: Person[];
  roles: string[];
  listId: string;
  addLabel: string;
  onChange: (people: Person[]) => void;
}) {
  const update = (i: number, patch: Partial<Person>) => onChange(people.map((p, k) => (k === i ? { ...p, ...patch } : p)));
  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{title}</h3>
      <datalist id={listId}>
        {roles.map((r) => (
          <option key={r} value={r} />
        ))}
      </datalist>
      <div className="space-y-2">
        {people.map((p, i) => (
          <div key={i} className="flex min-w-0 flex-wrap items-center gap-2 sm:flex-nowrap">
            <input
              className={`${inputClass} min-w-0 flex-[2_1_12rem]`}
              value={p.name}
              onChange={(e) => update(i, { name: e.target.value })}
              placeholder="Nome completo"
              aria-label={`${title}: nome ${i + 1}`}
            />
            <input
              className={`${inputClass} min-w-0 flex-[1_1_9rem]`}
              list={listId}
              value={p.role}
              onChange={(e) => update(i, { role: e.target.value })}
              placeholder="Função / qualidade"
              aria-label={`${title}: função ${i + 1}`}
            />
            <button
              type="button"
              onClick={() => onChange(people.filter((_, k) => k !== i))}
              aria-label={`Remover ${p.name || "linha"}`}
              className="h-10 shrink-0 rounded-xl px-3 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              Remover
            </button>
          </div>
        ))}
      </div>
      <button
        type="button"
        onClick={() => onChange([...people, { name: "", role: "" }])}
        className="text-sm text-primary underline-offset-2 hover:underline"
      >
        + {addLabel}
      </button>
    </div>
  );
}


import { useMemo, useState } from "react";
import {
  AlertCircle, ArrowUpDown, CheckCircle2, ChevronLeft, ChevronRight, LoaderCircle,
  RefreshCw, WifiOff,
} from "lucide-react";

export function PageHeader({ eyebrow, title, description, actions }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  );
}

export function Panel({ title, description, action, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      {(title || description || action) && (
        <div className="panel-heading">
          <div>
            {title && <h2>{title}</h2>}
            {description && <p>{description}</p>}
          </div>
          {action && <div className="panel-action">{action}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function MetricCard({ label, value, note, icon: Icon, tone = "blue" }) {
  return (
    <article className={`metric-card tone-${tone}`}>
      <div className="metric-copy">
        <span>{label}</span>
        <strong>{value ?? "—"}</strong>
        {note && <small>{note}</small>}
      </div>
      {Icon && <span className="metric-icon"><Icon size={19} /></span>}
    </article>
  );
}

export function StatusBadge({ value, className = "" }) {
  const text = value === undefined || value === null || value === "" ? "Unknown" : String(value);
  const normalized = text.toLowerCase();
  const tone = ["running", "online", "connected", "trusted", "completed", "active", "success"].some((part) => normalized.includes(part))
    ? "good"
    : ["error", "failed", "untrusted", "revoked", "offline", "inactive", "stopped"].some((part) => normalized.includes(part))
      ? "bad"
      : ["starting", "pending", "warning", "suspicious", "standby"].some((part) => normalized.includes(part))
        ? "warn"
        : "neutral";
  return <span className={`status-badge ${tone} ${className}`}>{text}</span>;
}

export function LoadingState({ label = "Loading data…" }) {
  return <div className="state-box"><LoaderCircle className="spin" size={18} />{label}</div>;
}

export function ErrorState({ error, onRetry }) {
  return (
    <div className="state-box state-error">
      <AlertCircle size={18} />
      <span>{error || "Something went wrong."}</span>
      {onRetry && <button className="icon-button" aria-label="Retry" onClick={onRetry}><RefreshCw size={15} /></button>}
    </div>
  );
}

export function EmptyState({ title = "No records yet", detail = "Data will appear here when the backend has records." }) {
  return <div className="empty-state"><span className="empty-mark">—</span><strong>{title}</strong><p>{detail}</p></div>;
}

export function Notice({ tone = "info", children }) {
  const Icon = tone === "success" ? CheckCircle2 : tone === "warning" ? WifiOff : AlertCircle;
  return <div className={`notice notice-${tone}`}><Icon size={17} /><div>{children}</div></div>;
}

export function Feedback({ error, message }) {
  if (error) return <Notice tone="error">{error}</Notice>;
  if (message) return <Notice tone="success">{message}</Notice>;
  return null;
}

export function ActionButton({ children, busy = false, variant = "primary", ...props }) {
  return (
    <button className={`button button-${variant}`} disabled={busy || props.disabled} {...props}>
      {busy && <LoaderCircle className="spin" size={15} />}
      {children}
    </button>
  );
}

export function FormField({ label, children, hint }) {
  return <label className="form-field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

export function DataTable({
  columns, rows, rowKey = "id", emptyTitle, emptyDetail, onRowClick,
  sortable = false, pageSize = 0,
}) {
  const [sort, setSort] = useState({ key: "", direction: "ascending" });
  const [page, setPage] = useState(0);
  const tableRows = Array.isArray(rows) ? rows : [];
  const sortedRows = useMemo(() => {
    if (!sortable || !sort.key) return tableRows;
    return [...tableRows].sort((left, right) => {
      const a = left[sort.key];
      const b = right[sort.key];
      if (a == null || b == null) return a == null ? (b == null ? 0 : -1) : 1;
      if (typeof a === "number" && typeof b === "number") {
        return sort.direction === "ascending" ? a - b : b - a;
      }
      const comparison = String(a).localeCompare(String(b), undefined, {
        numeric: true,
        sensitivity: "base",
      });
      return sort.direction === "ascending" ? comparison : -comparison;
    });
  }, [tableRows, sort, sortable]);

  if (tableRows.length === 0) {
    return <EmptyState title={emptyTitle} detail={emptyDetail} />;
  }
  const pageCount = pageSize > 0 ? Math.ceil(sortedRows.length / pageSize) : 1;
  const currentPage = Math.min(page, pageCount - 1);
  const visibleRows = pageSize > 0
    ? sortedRows.slice(currentPage * pageSize, (currentPage + 1) * pageSize)
    : sortedRows;
  return (
    <>
      <div className="table-scroll">
        <table className="data-table">
          <thead><tr>{columns.map((column) => {
            const canSort = sortable && column.sortable !== false;
            const active = sort.key === column.key;
            return (
              <th key={column.key} aria-sort={active ? sort.direction : "none"}>
                {canSort ? (
                  <button
                    className="table-sort"
                    onClick={() => {
                      setSort((current) => ({
                        key: column.key,
                        direction: current.key === column.key && current.direction === "ascending"
                          ? "descending"
                          : "ascending",
                      }));
                      setPage(0);
                    }}
                  >
                    {column.label}
                    <ArrowUpDown size={12} aria-hidden="true" />
                  </button>
                ) : column.label}
              </th>
            );
          })}</tr></thead>
          <tbody>
            {visibleRows.map((row, index) => (
              <tr
                key={row[rowKey] ?? row.id ?? index}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={onRowClick ? "clickable-row" : ""}
              >
                {columns.map((column) => (
                  <td key={column.key}>
                    {column.render ? column.render(row[column.key], row) : (row[column.key] ?? "—")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pageSize > 0 && pageCount > 1 && (
        <div className="table-pagination">
          <span>{currentPage * pageSize + 1}–{Math.min((currentPage + 1) * pageSize, sortedRows.length)} of {sortedRows.length}</span>
          <div>
            <button className="icon-button" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)} aria-label="Previous page"><ChevronLeft size={15} /></button>
            <button className="icon-button" disabled={currentPage >= pageCount - 1} onClick={() => setPage(currentPage + 1)} aria-label="Next page"><ChevronRight size={15} /></button>
          </div>
        </div>
      )}
    </>
  );
}

export function LineChart({ data, xKey = "round", series, height = 220 }) {
  if (!Array.isArray(data) || data.length === 0) {
    return <EmptyState title="No chart data" detail="The API has not returned any measurements for this chart." />;
  }
  const width = 720;
  const pad = { top: 16, right: 20, bottom: 30, left: 44 };
  const values = data.flatMap((item) => series
    .map((line) => item[line.key])
    .filter((value) => value !== null && value !== undefined && value !== "")
    .map(Number)
    .filter(Number.isFinite));
  if (!values.length) return <EmptyState title="No numeric measurements" />;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const x = (index) => pad.left + (data.length < 2 ? 0 : (index / (data.length - 1)) * (width - pad.left - pad.right));
  const y = (value) => pad.top + (1 - (Number(value) - min) / span) * (height - pad.top - pad.bottom);

  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        {series.map((line) => <span key={line.key}><i style={{ background: line.color }} />{line.label}</span>)}
      </div>
      <svg className="line-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Training metric chart">
        {[0, 0.5, 1].map((fraction) => {
          const cy = pad.top + fraction * (height - pad.top - pad.bottom);
          const value = max - fraction * span;
          return (
            <g key={fraction}>
              <line x1={pad.left} y1={cy} x2={width - pad.right} y2={cy} className="chart-grid" />
              <text x={pad.left - 8} y={cy + 4} textAnchor="end" className="chart-label">{value.toFixed(1)}</text>
            </g>
          );
        })}
        {series.map((line) => {
          const points = data.flatMap((item, index) => {
            const value = item[line.key];
            return value === null || value === undefined || value === "" || !Number.isFinite(Number(value))
              ? []
              : [`${x(index)},${y(value)}`];
          }).join(" ");
          return (
            <g key={line.key}>
              {points && <polyline points={points} fill="none" stroke={line.color} strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />}
              {data.map((item, index) => item[line.key] == null || item[line.key] === "" ? null : (
                <circle key={`${line.key}-${index}`} cx={x(index)} cy={y(item[line.key])} r="3" fill={line.color}>
                  <title>{`${line.label} · ${xKey} ${item[xKey]} · ${Number(item[line.key]).toFixed(2)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
        {data.map((item, index) => index % Math.max(1, Math.ceil(data.length / 8)) === 0 && (
          <text key={`x-${index}`} x={x(index)} y={height - 8} textAnchor="middle" className="chart-label">{item[xKey]}</text>
        ))}
      </svg>
    </div>
  );
}

export function DataState({ loading, error, refresh, children }) {
  if (loading) return <LoadingState />;
  if (error) return <ErrorState error={error} onRetry={refresh} />;
  return children;
}

export function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

export function formatPercent(value, digits = 1) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(digits)}%` : "—";
}

export function formatNumber(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

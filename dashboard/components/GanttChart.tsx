"use client";

import { phases } from "@/lib/data";
import { Star } from "lucide-react";

export default function GanttChart() {
  const totalMonths = 12;
  const colWidth = `${100 / (totalMonths + 1)}%`;

  return (
    <div className="overflow-x-auto">
      <div className="min-w-[720px]">
        {/* Month headers */}
        <div className="flex items-end mb-3">
          <div className="text-[10px] uppercase tracking-widest text-navy-400 font-semibold w-40">
            Phase
          </div>
          <div className="flex-1 grid" style={{ gridTemplateColumns: `repeat(${totalMonths}, 1fr)` }}>
            {Array.from({ length: totalMonths }, (_, i) => (
              <div key={i} className="text-[10px] text-navy-400 text-center font-medium">
                M{i + 1}
              </div>
            ))}
          </div>
        </div>

        {/* Phase bars */}
        <div className="space-y-2.5">
          {phases.map((p) => (
            <div key={p.id} className="flex items-center">
              <div className="w-40 pr-3">
                <div className="text-xs font-semibold text-navy-700">{p.id}</div>
                <div className="text-[10px] text-navy-500 leading-tight">{p.label}</div>
              </div>
              <div className="flex-1 relative h-7 bg-navy-50 rounded">
                <div className="absolute inset-y-0 grid" style={{
                  gridTemplateColumns: `repeat(${totalMonths}, 1fr)`,
                  width: "100%",
                }}>
                  {/* Track grid lines */}
                  {Array.from({ length: totalMonths }, (_, i) => (
                    <div key={i} className="border-r border-navy-100/60 last:border-r-0" />
                  ))}
                </div>
                <div
                  className="absolute top-1 bottom-1 rounded flex items-center justify-center text-[10px] font-bold text-white shadow-sm"
                  style={{
                    left: `${((p.startMonth - 1) / totalMonths) * 100}%`,
                    width: `${(p.duration / totalMonths) * 100}%`,
                    backgroundColor: p.color,
                  }}
                >
                  {p.id}
                </div>
                {p.milestone && (
                  <div
                    className="absolute -top-1 -translate-x-1/2"
                    style={{ left: `${(p.startMonth + p.duration - 1) / totalMonths * 100}%` }}
                    title={p.milestoneLabel}
                  >
                    <Star
                      size={16}
                      className="text-gold-500 fill-gold-300 drop-shadow"
                    />
                    <div className="text-[9px] text-navy-600 font-semibold whitespace-nowrap -translate-x-1/2 mt-0.5 absolute left-1/2">
                      {p.milestone}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Legend */}
        <div className="mt-8 pt-4 border-t border-navy-100 flex flex-wrap items-center gap-4 text-[11px]">
          <div className="flex items-center gap-1.5">
            <Star size={14} className="text-gold-500 fill-gold-300" />
            <span className="text-navy-600">Milestone</span>
          </div>
          {phases.map((p) => (
            <div key={p.id} className="flex items-center gap-1.5">
              <div className="w-3 h-3 rounded" style={{ backgroundColor: p.color }} />
              <span className="text-navy-600">{p.id}: {p.label}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

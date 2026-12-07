import GanttChart from "@/components/GanttChart";
import { phases, deliverables } from "@/lib/data";
import { Star, CalendarDays, Flag } from "lucide-react";

export default function RoadmapPage() {
  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <div>
        <h1 className="section-title">12-Month Implementation Roadmap</h1>
        <p className="section-subtitle">
          Five phases · Five reviewable milestones · Slack between phases for risk absorption.
        </p>
      </div>

      {/* Top stats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="card p-4">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] uppercase tracking-widest text-navy-400">Phases</span>
            <CalendarDays size={14} className="text-gold-500" />
          </div>
          <div className="text-2xl font-bold text-navy-700">5</div>
          <div className="text-[11px] text-navy-500">Each independently useful</div>
        </div>
        <div className="card p-4">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] uppercase tracking-widest text-navy-400">Milestones</span>
            <Star size={14} className="text-gold-500" />
          </div>
          <div className="text-2xl font-bold text-navy-700">5</div>
          <div className="text-[11px] text-navy-500">MS1 (M2) → MS5 (M12)</div>
        </div>
        <div className="card p-4">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] uppercase tracking-widest text-navy-400">Deliverables</span>
            <Flag size={14} className="text-gold-500" />
          </div>
          <div className="text-2xl font-bold text-navy-700">5</div>
          <div className="text-[11px] text-navy-500">D1 → D5 acceptance criteria</div>
        </div>
        <div className="card p-4">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] uppercase tracking-widest text-navy-400">Total Duration</span>
            <CalendarDays size={14} className="text-gold-500" />
          </div>
          <div className="text-2xl font-bold text-navy-700">12 mo</div>
          <div className="text-[11px] text-navy-500">Single-PI · Self-funded</div>
        </div>
      </div>

      {/* Gantt */}
      <div className="card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">Phased Roadmap with Milestones</h3>
          <span className="text-[10px] text-navy-400">★ = milestone delivery</span>
        </div>
        <div className="card-body">
          <GanttChart />
        </div>
      </div>

      {/* Phase details */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {phases.map((p) => (
          <div key={p.id} className="card">
            <div className="card-header">
              <div className="flex items-center gap-3">
                <div
                  className="w-9 h-9 rounded-lg flex items-center justify-center text-white text-xs font-bold"
                  style={{ backgroundColor: p.color }}
                >
                  {p.phase}
                </div>
                <div>
                  <div className="text-sm font-semibold text-navy-700">{p.label}</div>
                  <div className="text-[10px] text-navy-500">
                    Months {p.startMonth}–{p.startMonth + p.duration - 1}
                  </div>
                </div>
              </div>
              <div className="text-right">
                <div className="text-[10px] uppercase tracking-widest text-navy-400">Milestone</div>
                <div className="text-sm font-bold text-gold-500">{p.milestone}</div>
              </div>
            </div>
            <div className="card-body">
              <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">
                {p.milestoneLabel}
              </div>
              <div className="text-xs text-navy-600">
                Reviewable artefact: a DRDO reviewer can inspect the milestone deliverables
                and verify the acceptance criteria before authorising progression to the next phase.
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Deliverables table */}
      <div className="card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">Deliverables and Acceptance Criteria</h3>
        </div>
        <div className="card-body p-0">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-navy-50 border-b border-navy-100">
                <th className="text-left text-xs uppercase tracking-widest text-navy-400 font-semibold px-4 py-3 w-12">#</th>
                <th className="text-left text-xs uppercase tracking-widest text-navy-400 font-semibold px-4 py-3">Deliverable</th>
                <th className="text-left text-xs uppercase tracking-widest text-navy-400 font-semibold px-4 py-3">Acceptance Criterion</th>
                <th className="text-left text-xs uppercase tracking-widest text-navy-400 font-semibold px-4 py-3 w-20">Month</th>
              </tr>
            </thead>
            <tbody>
              {deliverables.map((d, i) => (
                <tr key={d.id} className={i % 2 === 0 ? "bg-white" : "bg-navy-50/30"}>
                  <td className="px-4 py-3">
                    <span className="inline-flex items-center justify-center w-7 h-7 rounded-md bg-navy-700 text-white text-[10px] font-bold">
                      {d.id}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <div className="text-xs font-semibold text-navy-700">{d.name}</div>
                    <div className="text-[10px] text-navy-500 mt-0.5">{d.description}</div>
                  </td>
                  <td className="px-4 py-3 text-[11px] text-navy-600">{d.acceptance}</td>
                  <td className="px-4 py-3">
                    <span className="text-sm font-bold text-gold-500">{d.month}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

"use client";

import { risks, Risk } from "@/lib/data";
import { useState } from "react";

function riskColor(l: number, i: number) {
  const score = l * i;
  if (score <= 6) return { bg: "#E5F0E0", border: "#7FB37A", text: "#3F8A5E", label: "Low" };
  if (score <= 12) return { bg: "#FBEED0", border: "#E0A53D", text: "#8B6320", label: "Medium" };
  return { bg: "#F4D6D2", border: "#B5443A", text: "#7A2A22", label: "High" };
}

export default function RiskMatrix() {
  const [selected, setSelected] = useState<Risk | null>(risks[0]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      {/* Heat map */}
      <div className="lg:col-span-2 card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">Likelihood × Impact Heat Map</h3>
          <span className="text-xs text-navy-400">8 identified risks</span>
        </div>
        <div className="card-body">
          <div className="flex">
            {/* Y-axis label */}
            <div className="flex items-center">
              <div className="text-[10px] uppercase tracking-widest text-navy-400 font-semibold rotate-180 [writing-mode:vertical-rl]">
                Impact →
              </div>
            </div>

            {/* Grid */}
            <div className="flex-1 ml-3">
              <div className="grid grid-cols-5 gap-1.5">
                {Array.from({ length: 5 }, (_, rowIdx) => {
                  const impact = 5 - rowIdx;
                  return Array.from({ length: 5 }, (_, colIdx) => {
                    const likelihood = colIdx + 1;
                    const cellRisks = risks.filter(r => r.likelihood === likelihood && r.impact === impact);
                    const c = riskColor(likelihood, impact);
                    return (
                      <div
                        key={`${impact}-${likelihood}`}
                        className="aspect-square rounded-md border flex flex-col items-center justify-center p-1 relative cursor-pointer hover:scale-105 transition-transform"
                        style={{ backgroundColor: c.bg, borderColor: c.border }}
                        onClick={() => cellRisks[0] && setSelected(cellRisks[0])}
                        title={`L=${likelihood}, I=${impact}`}
                      >
                        {cellRisks.map(r => (
                          <span
                            key={r.id}
                            className="text-[9px] font-bold text-center leading-tight"
                            style={{ color: c.text }}
                          >
                            {r.id}
                          </span>
                        ))}
                      </div>
                    );
                  });
                }).flat()}
              </div>

              {/* X-axis label */}
              <div className="text-[10px] uppercase tracking-widest text-navy-400 font-semibold text-center mt-2">
                Likelihood →
              </div>

              {/* X-axis labels */}
              <div className="grid grid-cols-5 gap-1.5 mt-1">
                {["Rare", "Unlikely", "Possible", "Likely", "Frequent"].map((l, i) => (
                  <div key={l} className="text-[9px] text-navy-500 text-center">{l}</div>
                ))}
              </div>
            </div>
          </div>

          {/* Y-axis labels */}
          <div className="grid grid-cols-5 gap-1.5 mt-2 ml-7">
            {["Minor", "Moderate", "Significant", "Major", "Severe"].reverse().map((l) => (
              <div key={l} className="text-[9px] text-navy-500 text-center">{l}</div>
            ))}
          </div>
        </div>
      </div>

      {/* Selected risk detail */}
      <div className="card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">
            {selected ? selected.id : "Select a Risk"}
          </h3>
          {selected && (
            <span
              className="badge"
              style={{
                backgroundColor: riskColor(selected.likelihood, selected.impact).bg,
                color: riskColor(selected.likelihood, selected.impact).text,
              }}
            >
              {riskColor(selected.likelihood, selected.impact).label}
            </span>
          )}
        </div>
        <div className="card-body space-y-4">
          {selected ? (
            <>
              <div>
                <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">Risk</div>
                <div className="text-sm font-semibold text-navy-700">{selected.label}</div>
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <div className="text-[10px] uppercase text-navy-400 mb-1">Likelihood</div>
                  <div className="font-bold text-navy-700 text-lg">{selected.likelihood}/5</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-navy-400 mb-1">Impact</div>
                  <div className="font-bold text-navy-700 text-lg">{selected.impact}/5</div>
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">Category</div>
                <div className="text-xs text-navy-600 capitalize">{selected.category}</div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">Mitigation</div>
                <div className="text-xs text-navy-600 leading-relaxed">{selected.mitigation}</div>
              </div>
            </>
          ) : (
            <div className="text-sm text-navy-400 py-8 text-center">Click a cell to view risk details</div>
          )}
        </div>
      </div>
    </div>
  );
}

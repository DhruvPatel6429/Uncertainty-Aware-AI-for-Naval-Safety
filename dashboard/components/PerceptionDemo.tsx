"use client";

import { useState } from "react";
import { Eye, Gauge, Crosshair } from "lucide-react";

type Detection = {
  id: string;
  label: string;
  x: number; y: number; w: number; h: number;
  confidence: number;       // 0-1
  epistemicUnc: number;     // 0-1 (high = model is unsure)
  isOOD: boolean;
};

// Synthetic "maritime scene" detections — illustrates how the perception module
// produces calibrated, decomposed uncertainty alongside each detection.
const detections: Detection[] = [
  { id: "D1", label: "Cargo Vessel", x: 18, y: 30, w: 22, h: 16, confidence: 0.94, epistemicUnc: 0.08, isOOD: false },
  { id: "D2", label: "Fishing Boat", x: 56, y: 22, w: 11, h: 9,  confidence: 0.78, epistemicUnc: 0.22, isOOD: false },
  { id: "D3", label: "Buoy",         x: 72, y: 60, w: 5,  h: 6,  confidence: 0.91, epistemicUnc: 0.05, isOOD: false },
  { id: "D4", label: "Unknown",      x: 38, y: 65, w: 8,  h: 6,  confidence: 0.42, epistemicUnc: 0.78, isOOD: true  },
  { id: "D5", label: "Speedboat",    x: 80, y: 38, w: 7,  h: 5,  confidence: 0.83, epistemicUnc: 0.18, isOOD: false },
];

export default function PerceptionDemo() {
  const [selected, setSelected] = useState<Detection>(detections[3]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      {/* "Scene" visualization */}
      <div className="lg:col-span-2 card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">Maritime Perception Scene</h3>
          <span className="text-[10px] text-navy-400">Bayesian YOLO + Conformal Calibration</span>
        </div>
        <div className="card-body">
          <div className="relative aspect-[16/9] bg-gradient-to-b from-navy-100 to-navy-200 rounded-lg overflow-hidden border border-navy-200">
            {/* Horizon line */}
            <div className="absolute top-[35%] left-0 right-0 h-px bg-navy-300/60" />
            {/* Sea wave bands */}
            <div className="absolute top-[35%] left-0 right-0 bottom-0 bg-gradient-to-b from-navy-200/30 to-navy-300/30" />

            {/* Detections */}
            {detections.map((d) => {
              const isSel = d.id === selected.id;
              const stroke = d.isOOD ? "#B5443A" : d.epistemicUnc > 0.4 ? "#E0A53D" : "#3F8A5E";
              return (
                <button
                  key={d.id}
                  onClick={() => setSelected(d)}
                  className="absolute border-2 rounded transition-all"
                  style={{
                    left: `${d.x}%`, top: `${d.y}%`,
                    width: `${d.w}%`, height: `${d.h}%`,
                    borderColor: stroke,
                    backgroundColor: `${stroke}20`,
                    boxShadow: isSel ? `0 0 0 3px ${stroke}80` : "none",
                  }}
                >
                  <div
                    className="absolute -top-5 left-0 text-[9px] font-bold px-1.5 py-0.5 rounded text-white whitespace-nowrap"
                    style={{ backgroundColor: stroke }}
                  >
                    {d.label} · {(d.confidence * 100).toFixed(0)}%
                  </div>
                  {d.isOOD && (
                    <div className="absolute inset-0 flex items-center justify-center">
                      <Crosshair size={14} className="text-red-700" />
                    </div>
                  )}
                </button>
              );
            })}
          </div>

          <div className="mt-3 flex items-center justify-between text-[10px]">
            <div className="flex items-center gap-3">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-green-500" />
                <span className="text-navy-600">High confidence</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-gold-400" />
                <span className="text-navy-600">Epistemic high</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-red-500" />
                <span className="text-navy-600">OOD / reject</span>
              </span>
            </div>
            <span className="text-navy-400">Click a detection to inspect</span>
          </div>
        </div>
      </div>

      {/* Selected detection details */}
      <div className="card">
        <div className="card-header">
          <h3 className="text-sm font-semibold text-navy-700">
            Detection {selected.id} — {selected.label}
          </h3>
        </div>
        <div className="card-body space-y-5">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-lg bg-navy-50 p-3">
              <div className="text-[10px] uppercase tracking-widest text-navy-400">Confidence</div>
              <div className="text-2xl font-bold text-navy-700 mt-1">
                {(selected.confidence * 100).toFixed(0)}%
              </div>
              <div className="mt-1.5 h-1.5 rounded-full bg-navy-100 overflow-hidden">
                <div
                  className="h-full bg-navy-700"
                  style={{ width: `${selected.confidence * 100}%` }}
                />
              </div>
            </div>
            <div className="rounded-lg bg-gold-50 p-3">
              <div className="text-[10px] uppercase tracking-widest text-gold-600">Epistemic Unc.</div>
              <div className="text-2xl font-bold text-gold-600 mt-1">
                {(selected.epistemicUnc * 100).toFixed(0)}%
              </div>
              <div className="mt-1.5 h-1.5 rounded-full bg-gold-100 overflow-hidden">
                <div
                  className="h-full bg-gold-400"
                  style={{ width: `${selected.epistemicUnc * 100}%` }}
                />
              </div>
            </div>
          </div>

          <div>
            <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1.5">Status</div>
            {selected.isOOD ? (
              <div className="rounded-md bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-700 font-medium flex items-center gap-2">
                <Crosshair size={14} />
                OUT-OF-DISTRIBUTION — Reject option triggered
              </div>
            ) : selected.epistemicUnc > 0.4 ? (
              <div className="rounded-md bg-gold-50 border border-gold-200 px-3 py-2 text-xs text-gold-700 font-medium flex items-center gap-2">
                <Gauge size={14} />
                HIGH UNCERTAINTY — Flag for human review
              </div>
            ) : (
              <div className="rounded-md bg-green-50 border border-green-200 px-3 py-2 text-xs text-green-700 font-medium flex items-center gap-2">
                <Eye size={14} />
                ACCEPTED — Conformal coverage (1-α) verified
              </div>
            )}
          </div>

          <div>
            <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1.5">
              Conformal Coverage (1-α)
            </div>
            <div className="text-xs text-navy-600">
              Prediction set: <span className="font-mono font-semibold">{selected.label}</span>
            </div>
            <div className="text-xs text-navy-600 mt-1">
              α = 0.10 → empirical coverage 0.91 (calibration set n=1240)
            </div>
          </div>

          <div className="pt-2 border-t border-navy-100">
            <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">
              Audit Trail
            </div>
            <div className="text-[10px] text-navy-500 font-mono leading-relaxed">
              [t={Date.now() / 1000 | 0}] det={selected.id} conf={selected.confidence.toFixed(3)}<br/>
              epist={selected.epistemicUnc.toFixed(3)} ood={selected.isOOD ? "TRUE" : "FALSE"}<br/>
              action={"ACCEPTED" in {} ? "" : selected.isOOD ? "REJECT" : "PASS"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

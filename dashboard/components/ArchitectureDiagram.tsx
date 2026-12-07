"use client";

import { pipelineStages } from "@/lib/data";
import { ArrowRight, ChevronRight } from "lucide-react";

export default function ArchitectureDiagram() {
  return (
    <div className="space-y-6">
      {/* Pipeline row */}
      <div className="grid grid-cols-4 gap-3">
        {pipelineStages.map((stage, i) => (
          <div key={stage.id} className="relative">
            <div
              className="card p-4 h-full border-t-4"
              style={{ borderTopColor: stage.uqColor }}
            >
              <div className="text-xs uppercase tracking-widest text-navy-400 mb-1">
                Stage {i + 1}
              </div>
              <div className="text-sm font-bold text-navy-700 mb-1.5">{stage.name}</div>
              <div className="text-[11px] text-navy-500 leading-relaxed mb-3">
                {stage.description}
              </div>
              <div className="space-y-2 text-[10px]">
                <div>
                  <span className="text-navy-400 font-semibold">IN  </span>
                  <span className="text-navy-600">{stage.inputs.join(", ")}</span>
                </div>
                <div>
                  <span className="text-navy-400 font-semibold">OUT </span>
                  <span className="text-navy-600">{stage.outputs.join(", ")}</span>
                </div>
              </div>
              <div className="mt-3 pt-2 border-t border-navy-100 flex items-center gap-1.5">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: stage.uqColor }}
                />
                <span className="text-[10px] text-navy-600 font-medium">
                  {stage.uqMethod}
                </span>
              </div>
            </div>
            {i < pipelineStages.length - 1 && (
              <div className="absolute top-1/2 -right-3 -translate-y-1/2 z-10">
                <ChevronRight size={20} className="text-navy-300" />
              </div>
            )}
          </div>
        ))}
      </div>

      {/* UQ layer band */}
      <div className="rounded-xl border-2 border-gold-300 bg-gold-50 px-5 py-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-bold uppercase tracking-widest text-gold-600">
            Uncertainty Quantification Layer
          </span>
          <span className="text-[10px] text-gold-600">Threads through every stage</span>
        </div>
        <div className="grid grid-cols-4 gap-2 text-center">
          {["Bayesian DL", "Conformal Pred.", "Deep Ensembles", "Evidential DL"].map((m, i) => (
            <div key={m} className="bg-white rounded-md py-2 text-[11px] font-medium text-navy-700 border border-gold-200">
              {m}
            </div>
          ))}
        </div>
      </div>

      {/* Software stack band */}
      <div className="rounded-xl bg-navy-50 border border-navy-200 px-5 py-3">
        <div className="text-[10px] uppercase tracking-widest text-navy-400 mb-1">
          Software Stack
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-navy-600">
          <span>PyTorch</span><span>·</span>
          <span>Hydra</span><span>·</span>
          <span>MLflow</span><span>·</span>
          <span>Docker</span><span>·</span>
          <span>FastAPI</span><span>·</span>
          <span>React Dashboard</span>
        </div>
      </div>
    </div>
  );
}

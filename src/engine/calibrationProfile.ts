import type {
  CalibrationProfile,
  CalibrationProfilesMap,
  HardwareConfig,
} from './types';

export function getCalibrationFingerprint(
  hw: Pick<HardwareConfig, 'model' | 'gpu' | 'quant' | 'kvBytes'>,
  tp: number,
): string {
  return `${hw.model.id}:${hw.gpu.id}:${hw.quant.id}:kv${hw.kvBytes}:tp${tp}`;
}

export function findCalibrationProfile(
  profiles: CalibrationProfilesMap | undefined,
  hw: Pick<HardwareConfig, 'model' | 'gpu' | 'quant' | 'kvBytes'>,
  tp: number,
): CalibrationProfile | undefined {
  if (!profiles) return undefined;
  return profiles[getCalibrationFingerprint(hw, tp)];
}

/** Apply a matching profile's efficiency to a copy of hw; otherwise return hw unchanged. */
export function applyCalibrationProfile(
  hw: HardwareConfig,
  tp: number,
  profiles: CalibrationProfilesMap | undefined,
): { hardware: HardwareConfig; profile: CalibrationProfile | undefined } {
  const profile = findCalibrationProfile(profiles, hw, tp);
  if (!profile) return { hardware: hw, profile: undefined };
  return {
    hardware: { ...hw, bwEfficiency: profile.bwEfficiency, mfu: profile.mfu },
    profile,
  };
}

/** Profiles saved for the same model/GPU topology but a different TP or quant/KV precision. */
export function findOtherTopologyProfiles(
  profiles: CalibrationProfilesMap | undefined,
  hw: Pick<HardwareConfig, 'model' | 'gpu' | 'quant' | 'kvBytes'>,
  tp: number,
): CalibrationProfile[] {
  if (!profiles) return [];
  const activeFp = getCalibrationFingerprint(hw, tp);
  return Object.values(profiles).filter((p) => {
    if (p.fingerprint === activeFp) return false;
    const sameModelAndGpu = p.modelId === hw.model.id && p.gpuId === hw.gpu.id;
    return sameModelAndGpu || p.modelId === hw.model.id;
  });
}

export function createCalibrationProfile(input: {
  hw: Pick<HardwareConfig, 'model' | 'gpu' | 'quant' | 'kvBytes'>;
  tp: number;
  bwEfficiency: number;
  mfu: number;
  mode: CalibrationProfile['mode'];
  sourceCreatedAt?: string;
}): CalibrationProfile {
  return {
    fingerprint: getCalibrationFingerprint(input.hw, input.tp),
    modelId: input.hw.model.id,
    gpuId: input.hw.gpu.id,
    quantId: input.hw.quant.id,
    kvBytes: input.hw.kvBytes,
    tp: input.tp,
    bwEfficiency: Number(input.bwEfficiency.toFixed(3)),
    mfu: Number(input.mfu.toFixed(3)),
    mode: input.mode,
    sourceCreatedAt: input.sourceCreatedAt,
    updatedAt: new Date().toISOString(),
  };
}

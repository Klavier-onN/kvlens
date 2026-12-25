import type { BenchmarkReport } from '../engine/types';
import l40sClosed from '../../examples/reports/l40s-qwen25-32b-closed.json';
import h100Closed from '../../examples/reports/h100-qwen3-32b-closed.json';
import b200Closed from '../../examples/reports/b200-deepseek-r1-closed.json';
import mi300xOpen from '../../examples/reports/mi300x-qwen3-30b-openloop.json';

export interface ExampleReportEntry {
  id: string;
  filename: string;
  modelId: string;
  gpuId: string;
  quantId: string;
  kvBytes: number;
  tp: number;
  report: BenchmarkReport;
}

export const EXAMPLE_REPORTS: ExampleReportEntry[] = [
  {
    id: 'l40s-qwen25-32b-closed',
    filename: 'l40s-qwen25-32b-closed.json',
    modelId: 'qwen2.5-32b',
    gpuId: 'l40s',
    quantId: 'fp8',
    kvBytes: 1,
    tp: 2,
    report: l40sClosed as unknown as BenchmarkReport,
  },
  {
    id: 'h100-qwen3-32b-closed',
    filename: 'h100-qwen3-32b-closed.json',
    modelId: 'qwen3-32b',
    gpuId: 'h100-sxm',
    quantId: 'fp8',
    kvBytes: 2,
    tp: 2,
    report: h100Closed as unknown as BenchmarkReport,
  },
  {
    id: 'b200-deepseek-r1-closed',
    filename: 'b200-deepseek-r1-closed.json',
    modelId: 'deepseek-r1',
    gpuId: 'b200-sxm',
    quantId: 'fp8',
    kvBytes: 1,
    tp: 8,
    report: b200Closed as unknown as BenchmarkReport,
  },
  {
    id: 'mi300x-qwen3-30b-openloop',
    filename: 'mi300x-qwen3-30b-openloop.json',
    modelId: 'qwen3-30b-a3b',
    gpuId: 'mi300x',
    quantId: 'fp8',
    kvBytes: 2,
    tp: 2,
    report: mi300xOpen as unknown as BenchmarkReport,
  },
];

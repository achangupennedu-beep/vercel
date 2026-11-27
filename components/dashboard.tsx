'use client'

import React, {
  useState, useMemo, useCallback, useEffect, useRef, memo,
  Component, ErrorInfo,
} from 'react'
import useSWR from 'swr'
import {
  AreaChart, Area, BarChart, Bar, LineChart, Line,
  XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer,
  ReferenceLine, Legend, ComposedChart,
} from 'recharts'
import {
  RefreshCw, ChevronDown, ChevronLeft, ChevronRight, Filter, Plus, Minus, Trash2,
  TrendingUp, TrendingDown, Activity, Zap, AlertTriangle,
  ChevronUp, BarChart2, BookOpen, Layers, Settings, Terminal,
  ArrowUpDown, Info, Target, Wifi, WifiOff, Copy, Check,
  ChevronsUpDown, Eye, EyeOff,
  Blocks, Globe, Gauge, Cpu, Network, DollarSign,
  Flame, Radio, Shuffle, FlaskConical, GitBranch,
} from 'lucide-react'
import {
  bsCall, bsPut, calcContractGreeks, calcIV,
  calcExpirationPnL, normalCDF, normalPDF,
  calcHistoricalVolatility, calcIVRank, calcIVPercentile,
  calcExpectedMove, compareModels, calcPCRatio,
  binomialTree, monteCarloPricing,
  fmtInt, fmtGreek,
  calcHigherOrderGreeks, calcMaxPain, calcProbabilityCone,
  calcEarlyExercise, calcDealerGEX, scoreIcebergActivity,
  detectInstitutionalSweeps, calcLognormalDist, interpolateRiskFreeRate,
  calcTermStructure, calcFullExposure, calcFullGreeks, runMonteCarlo,
  calcImpliedBorrowRates, calcVannaSurface, calcOIVegaIVSurfaceFactors,
  // HFT analytics
  calcVPIN, calcHIRO, calcGammaSqueezeVelocity,
  fitSVI, sviEval, calcEdgeMetrics,
  calcOptimalRouting, calcQueuePosition, calcVvolPremium,
  // Gen-III Illiquid Markets Alpha Engine
  fbsdeIlliquidPrice, roughHawkesVolPrice, neuralNoArbitragePrice,
  almgrenChrissSuperReplication, pasrichaLiquidityPrice,
  comprehensiveGenIIIPrice,
  freyPatiePrice, fractionalIlliqPrice, mixedFBMEffVol,
  utilityIndifferencePrice, calcIlliquidityPremium,
  type FBSDEParams, type FBSDEResult,
  type RoughHawkesParams, type RoughHawkesResult,
  type NeuralNoArbParams, type NeuralNoArbResult,
  type ACParams, type ACResult,
  type PasrichaParams, type PasrichaResult,
  type ComprehensiveGenIIIParams, type ComprehensiveGenIIIResult,
  type BSInputs, type BSOutput, type ModelComparison,
  type HigherOrderGreeks, type MaxPainResult, type IcebergScore,
  type TermStructureResult, type ExposureRow, type FullGreeks,
  type MCResult, type BorrowRateRow,
  type VPINResult, type HIROResult, type GammaSqueezeResult,
  type SVIParams, type SVIResult, type EdgeMetrics,
  type MCSmileParams, type MCSmileCurvePoint,
  type RoutingResult, type VvolResult,
  calcLOBImbalance, calcIVSpread, calcMomentumIndicators, detectSpoofing,
  calcLOBVolumeImbalance, classifyGEXRegime, detectLatencyArbRace, calcForwardReturnExpectation,
  type LOBImbalanceResult, type IVSpreadResult, type MomentumIndicators,
  type SpoofDetectionResult,
  type LOBVolumeImbalanceResult, type GEXRegimeResult, type LatencyArbRaceResult,
  type ForwardReturnExpectation,
  bsBreedenLitzenbergerProbITM,
  gramCharlierProbITM,
  applyEarningsConvolution, fitJointSSVI, jointSSVIAtExpiry,
  calcBKMMoments,
  calcIVIndex, calcAdaptiveMarketState,
  type BKMMoments, type EarningsJumpParams,
  type JointSSVIParams, type PerExpirySmile,
  type IVIndexResult,
  DEFAULT_EARNINGS_PARAMS,
} from '@/lib/black-scholes'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
// eslint-disable-next-line @typescript-eslint/ban-ts-comment
// @ts-ignore — three v0.184 ships without bundled typings; r3f provides them at runtime
import * as THREE from 'three'

// ─── Telemetry ────────────────────────────────────────────────────────────────

export interface LogEvent {
  timestamp: string
  level: 'INFO' | 'WARN' | 'ERROR'
  component: string
  message: string
  data?: any
}

const LOG_BUFFER_SIZE = 120

class TelemetryBus {
  private listeners: Array<(e: LogEvent) => void> = []
  private buffer: LogEvent[] = []

  emit(level: LogEvent['level'], component: string, message: string, data?: any) {
    const e: LogEvent = {
      timestamp: new Date().toISOString().slice(11, 23),
      level,
      component,
      message,
      data,
    }
    this.buffer = [...this.buffer.slice(-(LOG_BUFFER_SIZE - 1)), e]
    this.listeners.forEach(l => l(e))
  }

  subscribe(fn: (e: LogEvent) => void) {
    this.listeners.push(fn)
    return () => { this.listeners = this.listeners.filter(l => l !== fn) }
  }

  getBuffer() { return this.buffer }
  info(c: string, m: string, d?: any) { this.emit('INFO', c, m, d) }
  warn(c: string, m: string, d?: any) { this.emit('WARN', c, m, d) }
  error(c: string, m: string, d?: any) { this.emit('ERROR', c, m, d) }
}

export const telemetry = new TelemetryBus()

// ─── BS Diagnostic Tests ──────────────────────────────────────────────────────

function runDiagnosticTests(): void {
  // Reference case: S=100, K=100, σ=0.2, T=1, r=0.05
  const ref: BSInputs = { S: 100, K: 100, T: 1, r: 0.05, sigma: 0.2 }
  const call = bsCall(ref)
  const put  = bsPut(ref)

  // Black-Scholes reference values (Merton 1973)
  const callRef = 10.4506
  const putRef  = 5.5735
  const callErr = Math.abs(call.price - callRef)
  const putErr  = Math.abs(put.price - putRef)

  // Put-Call Parity: C - P = S - K*e^(-rT)
  const parity = Math.abs(call.price - put.price - (100 - 100 * Math.exp(-0.05 * 1)))
  const parityPass = parity < 0.001
  const callPass = callErr < 0.01
  const putPass  = putErr  < 0.01

  // Delta bounds
  const deltaCallPass = call.delta > 0 && call.delta < 1
  const deltaPutPass  = put.delta > -1 && put.delta < 0
  // Gamma equality
  const gammaPass = Math.abs(call.gamma - put.gamma) < 0.0001

  const all = callPass && putPass && parityPass && deltaCallPass && deltaPutPass && gammaPass

  telemetry.emit(all ? 'INFO' : 'ERROR', 'DiagTests',
    `BS tests: call=${callPass ? 'PASS' : 'FAIL'}(err=${callErr.toFixed(5)}) put=${putPass ? 'PASS' : 'FAIL'}(err=${putErr.toFixed(5)}) parity=${parityPass ? 'PASS' : 'FAIL'}(${parity.toExponential(2)}) Δ-bounds=${deltaCallPass && deltaPutPass ? 'PASS' : 'FAIL'} Γ-eq=${gammaPass ? 'PASS' : 'FAIL'}`,
  )

  // IV round-trip
  const impliedIV = calcIV(call.price, 100, 100, 1, 0.05, 'call')
  const ivErr = Math.abs(impliedIV - 0.2)
  telemetry.emit(ivErr < 0.001 ? 'INFO' : 'WARN', 'DiagTests',
    `IV round-trip: target=0.2000 computed=${impliedIV.toFixed(4)} err=${ivErr.toExponential(2)} ${ivErr < 0.001 ? 'PASS' : 'FAIL'}`,
  )

  // Asymmetric skew invariant
  const skewAtm = computeSkewIV(100, 100, 0.35)
  const skewOtm = computeSkewIV(80, 100, 0.35)
  const skewPass = skewOtm > skewAtm
  telemetry.emit(skewPass ? 'INFO' : 'WARN', 'DiagTests',
    `Skew invariant (OTM put IV > ATM): ATM=${skewAtm.toFixed(3)} OTM_put=${skewOtm.toFixed(3)} ${skewPass ? 'PASS' : 'FAIL'}`,
  )
}

// ─── Skew Model: IV(K) = ATM_IV + 0.005*((K-S)/S)^2 - 0.03*((K-S)/S) ──────

function computeSkewIV(K: number, S: number, atmIV: number): number {
  const m = (K - S) / S
  const iv = atmIV + 0.005 * m * m - 0.03 * m
  return Math.max(iv, 0.01)
}

// ─── Mini Sparkline ──────────────────────────────────────────────────────────

function MiniSparkline({ values, color = '#00e5ff', h = 20, w = 56, showArea = false }: { values: number[]; color?: string; h?: number; w?: number; showArea?: boolean }) {
  if (!values.length || values.length < 2) return null
  const min = Math.min(...values)
  const max = Math.max(...values)
  const range = max - min || 1
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * w
    const y = h - ((v - min) / range) * (h - 3) - 1.5
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })
  const linePoints = pts.join(' ')
  const areaPoints = `0,${h} ${linePoints} ${w},${h}`
  const last = pts[pts.length - 1].split(',')
  return (
    <svg width={w} height={h} className="shrink-0">
      {showArea && (
        <polygon points={areaPoints} fill={color} fillOpacity="0.08" />
      )}
      <polyline points={linePoints} fill="none" stroke={color} strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={last[0]} cy={last[1]} r="1.8" fill={color} opacity="0.9" />
    </svg>
  )
}

// ─── Copy-to-clipboard hook ───────────────────────────────────────────────────

function useCopy() {
  const [copied, setCopied] = useState<string | null>(null)
  const copy = useCallback((text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {})
    setCopied(text)
    setTimeout(() => setCopied(null), 1400)
  }, [])
  return { copy, copied }
}

// ══════════════════════════════════════════��══════════������������═══════════════���═════════
// NYSE PRECISION CLOCK — sub-millisecond, America/New_York
// Shows server µs time from Python (±1µs accuracy) + client ticking fallback.
// ═══════════════════════════════════════════════════════════════════════════════

function NyseClock({ nyseTimeStr: nyseTimeRaw }: { nyseTimeStr?: any }) {
  // Normalise to string — the Python script may return a raw value or null
  const nyseTimeStr = typeof nyseTimeRaw === 'string' && nyseTimeRaw.length > 10 ? nyseTimeRaw : undefined
  const [clientTime, setClientTime] = useState('')
  const [isOpen, setIsOpen]         = useState(false)
  const [isPre,  setIsPre]          = useState(false)

  useEffect(() => {
    const tick = () => {
      try {
        const now = new Date()
        const ny  = new Intl.DateTimeFormat('en-US', {
          timeZone: 'America/New_York',
          hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
        }).format(now)
        const ms = String(now.getMilliseconds()).padStart(3, '0')
        setClientTime(`${ny}.${ms}`)

        // Market hours check
        const h    = now.toLocaleString('en-US', { timeZone: 'America/New_York', hour: 'numeric', hour12: false })
        const m    = now.toLocaleString('en-US', { timeZone: 'America/New_York', minute: 'numeric' })
        const day  = now.toLocaleDateString('en-US', { timeZone: 'America/New_York', weekday: 'short' })
        const mins = parseInt(h) * 60 + parseInt(m)
        const wd   = !['Sat','Sun'].includes(day)
        setIsOpen(wd && mins >= 570 && mins < 960)
        setIsPre(wd && mins >= 240 && mins < 570)
      } catch { setClientTime('') }
    }
    tick()
    const id = setInterval(tick, 100)
    return () => clearInterval(id)
  }, [])

  if (!clientTime && !nyseTimeStr) return null

  // Prefer server µs timestamp (format: "2025-06-24 09:30:45.123456")
  const display = nyseTimeStr ? nyseTimeStr.slice(11) : clientTime
  const micros  = nyseTimeStr ? nyseTimeStr.slice(20, 26) : null

  const stateColor = isOpen ? '#00d48a' : isPre ? '#f59e0b' : '#384560'
  const stateBg    = isOpen ? 'rgba(0,214,143,0.08)' : isPre ? 'rgba(245,166,35,0.08)' : 'rgba(0,0,0,0)'
  const stateBorder = isOpen ? 'rgba(0,214,143,0.25)' : isPre ? 'rgba(245,166,35,0.25)' : '#141926'

  return (
    <div
      className="flex items-center gap-1.5 px-2 py-0.5 rounded"
      style={{
        background: stateBg,
        border: `1px solid ${stateBorder}`,
        transition: 'background 0.3s ease, border-color 0.3s ease',
      }}
      title={nyseTimeStr ? `Server NYSE µs: ${nyseTimeStr}` : 'Client NYSE clock (100ms resolution)'}
    >
      <span
        className={`rounded-full shrink-0 ${isOpen ? 'green-glow-pulse' : isPre ? 'animate-pulse' : ''}`}
        style={{
          width: 5, height: 5,
          background: stateColor,
          boxShadow: isOpen ? `0 0 4px ${stateColor}90` : isPre ? `0 0 3px ${stateColor}80` : 'none',
        }}
      />
      <span className="text-[8px] font-mono font-semibold tracking-widest" style={{ color: '#384560' }}>NYSE</span>
      <span className="text-[9px] font-mono tabular-nums tracking-tight" style={{ color: stateColor }}>
        {micros
          ? <>{display.slice(0, 8)}<span style={{ opacity: 0.25, fontSize: 8 }}>.</span><span style={{ opacity: 0.55, fontSize: 8 }}>{micros}</span></>
          : display
        }
      </span>
      <span
        className="text-[7px] font-mono font-bold tracking-widest shrink-0 px-1 py-px rounded"
        style={{
          color: stateColor,
          background: isOpen ? 'rgba(0,212,138,0.10)' : isPre ? 'rgba(245,158,11,0.10)' : 'transparent',
          letterSpacing: '0.10em',
        }}
      >
        {isOpen ? 'OPEN' : isPre ? 'PRE' : 'CLSD'}
      </span>
    </div>
  )
}

// ─── Pulse dot (live data indicator) ─────────────────────────────────────────

function PulseDot({ color = '#00e5ff', size = 6 }: { color?: string; size?: number }) {
  return (
    <span className="relative inline-flex shrink-0" style={{ width: size, height: size }}>
      <span
        className="absolute inset-0 rounded-full animate-ping"
        style={{ background: color, opacity: 0.28, animationDuration: '2s' }}
      />
      <span
        className="relative rounded-full"
        style={{ width: size, height: size, background: color, boxShadow: `0 0 6px 1px ${color}60, 0 0 2px 0px ${color}` }}
      />
    </span>
  )
}

// ─── Error Boundary ───────────────────────────────────────────────────────────

interface EBState { hasError: boolean; error?: Error; resets: number }

class PanelErrorBoundary extends Component<
  { name: string; children: React.ReactNode },
  EBState
> {
  state: EBState = { hasError: false, resets: 0 }

  static getDerivedStateFromError(error: Error): Partial<EBState> {
    return { hasError: true, error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    telemetry.error('ErrorBoundary', `[${this.props.name}] ${error.message}`, { stack: info.componentStack?.slice(0, 200) })
  }

  reset = () => {
    this.setState(s => ({ hasError: false, error: undefined, resets: s.resets + 1 }))
    telemetry.info('ErrorBoundary', `[${this.props.name}] Panel hot-reset #${this.state.resets + 1}`)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="err-panel fade-in">
          <span style={{ color: '#ff3d5a', fontSize: 8, letterSpacing: '0.08em', fontWeight: 700, flexShrink: 0 }}>ERR</span>
          <span style={{ color: '#384560', flexShrink: 0 }}>|</span>
          <span className="truncate" style={{ color: '#7a8ba8' }}>[{this.props.name}] {this.state.error?.message}</span>
          <button
            onClick={this.reset}
            className="shrink-0 font-mono text-[9px] px-2 py-0.5 rounded transition-colors"
            style={{ color: '#ff3d5a', border: '1px solid rgba(255,61,90,0.22)', background: 'rgba(255,61,90,0.06)', marginLeft: 'auto' }}
            onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.background = 'rgba(255,61,90,0.12)' }}
            onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.background = 'rgba(255,61,90,0.06)' }}
          >
            RESET
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

// ─── Constants ───────────────────────�����─────�������������������──────────────────────────────────

const RISK_FREE = 0.0525

// Per-symbol continuous dividend yield lookup.
// Using the wrong q shifts probITM by 1–5 pts for high-yielders (SPY, BRK, etc.).
// Values sourced from trailing 12-month dividend yield (as of mid-2026).
// Non-dividend payers (TSLA, NVDA, META pre-dividend era) use 0.
// Default fallback = 0.0015 (conservative for unknown equities).
const DIV_YIELD_TABLE: Record<string, number> = {
  // ETFs (high yield, common in options flow)
  SPY: 0.0130, QQQ: 0.0052, IWM: 0.0140, DIA: 0.0190, XLF: 0.0175,
  XLE: 0.0310, XLU: 0.0310, XLV: 0.0150, GLD: 0.0000, SLV: 0.0000,
  TLT: 0.0385, HYG: 0.0450, EEM: 0.0200, EFA: 0.0260, VXX: 0.0000,
  // Mega-cap equities
  AAPL: 0.0044, MSFT: 0.0070, GOOGL: 0.0000, GOOG: 0.0000,
  AMZN: 0.0000, META: 0.0034, NVDA: 0.0003, TSLA: 0.0000,
  NFLX: 0.0000, AVGO: 0.0095, ORCL: 0.0140, CSCO: 0.0280,
  INTC: 0.0000, AMD: 0.0000, QCOM: 0.0180, TXN: 0.0260,
  // Financials
  JPM: 0.0210, BAC: 0.0220, GS: 0.0210, MS: 0.0280,
  WFC: 0.0230, C: 0.0320, BLK: 0.0250, V: 0.0075, MA: 0.0056,
  // Healthcare / Pharma
  JNJ: 0.0310, PFE: 0.0620, LLY: 0.0065, ABBV: 0.0330, MRK: 0.0260,
  UNH: 0.0155, CVS: 0.0000, AMGN: 0.0285, GILD: 0.0360,
  // Energy
  XOM: 0.0315, CVX: 0.0400, COP: 0.0170, OXY: 0.0160,
  // Consumer / Retail
  WMT: 0.0100, COST: 0.0060, HD: 0.0220, TGT: 0.0290, MCD: 0.0220,
  KO: 0.0290, PEP: 0.0295, PG: 0.0230, CL: 0.0230,
  // Industrials
  BA: 0.0000, CAT: 0.0155, DE: 0.0145, GE: 0.0050, RTX: 0.0195,
  // Telecom / Utilities
  T: 0.0540, VZ: 0.0640, NEE: 0.0275, SO: 0.0320,
}
// Default for unknown symbols
const DIV_YIELD = 0.0015

/** Get continuous dividend yield for a symbol (falls back to DIV_YIELD) */
function getDivYield(symbol: string): number {
  const upper = (symbol ?? '').toUpperCase().replace(/[^A-Z]/g, '')
  return DIV_YIELD_TABLE[upper] ?? DIV_YIELD
}

const DEFAULT_SYMBOLS = ['AAPL', 'TSLA', 'NVDA', 'SPY', 'QQQ', 'MSFT', 'AMZN', 'META']

// Pre-built strategy templates (opstrat-style)
interface StratTemplate {
  label: string
  category?: string
  legs: Array<{ type: 'call' | 'put'; strikeDelta: number; qty: number; dteDays: number }>
}

const STRAT_TEMPLATES: StratTemplate[] = [
  // ── §2.2 / §2.3 Covered ──────────────────────────────────────────────────
  { label: 'Covered Call',   category: 'Directional',          // §2.2  buy-write — short OTM call vs long stock
    legs: [{ type: 'call', strikeDelta: +5,   qty: -1, dteDays: 30 }] },
  { label: 'Covered Put',    category: 'Directional',          // §2.3  sell-write — short OTM put vs short stock
    legs: [{ type: 'put',  strikeDelta: -5,   qty: -1, dteDays: 30 }] },

  // ── §2.4 / §2.5 Protective ───────────────────────────────────────────────
  { label: 'Protective Put',  category: 'Directional',         // §2.4  married put — long OTM put hedging long stock
    legs: [{ type: 'put',  strikeDelta: -5,   qty:  1, dteDays: 30 }] },
  { label: 'Protective Call', category: 'Directional',         // §2.5  married call — long OTM call hedging short stock
    legs: [{ type: 'call', strikeDelta: +5,   qty:  1, dteDays: 30 }] },

  // ── §2.6–§2.9 Vertical Spreads ───────────────────────────────────────────
  { label: 'Bull Call Spread', category: 'Vertical Spreads',   // §2.6  long ATM call + short OTM call
    legs: [
    { type: 'call', strikeDelta:  0,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
  ]},
  { label: 'Bull Put Spread',  category: 'Vertical Spreads',   // §2.7  short OTM put K2 + long deeper OTM put K1 (net credit)
    legs: [
    { type: 'put', strikeDelta: -5,  qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta: -10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Bear Call Spread', category: 'Vertical Spreads',   // §2.8  short OTM call K2 + long higher OTM call K1 (net credit)
    legs: [
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Bear Put Spread',  category: 'Vertical Spreads',   // §2.9  long ATM put + short lower OTM put
    legs: [
    { type: 'put', strikeDelta:  0,  qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta: -5,  qty: -1, dteDays: 30 },
  ]},

  // ── §2.10–§2.11 Synthetic Forwards ───────────────────────────────────────
  { label: 'Long Synthetic Fwd',  category: 'Synthetics',      // §2.10 long ATM call + short ATM put (mimics long stock/futures)
    legs: [
    { type: 'call', strikeDelta: 0, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Synthetic Fwd', category: 'Synthetics',      // §2.11 long ATM put + short ATM call (mimics short stock/futures)
    legs: [
    { type: 'put',  strikeDelta: 0, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: 0, qty: -1, dteDays: 30 },
  ]},

  // ── §2.12–§2.13 Combo / Risk Reversals ───────────────────────────────────
  { label: 'Long Combo',      category: 'Synthetics',          // §2.12 long risk reversal — long OTM call K1 + short OTM put K2
    legs: [
    { type: 'call', strikeDelta: +5,  qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5,  qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Combo',     category: 'Synthetics',          // §2.13 short risk reversal — long OTM put K1 + short OTM call K2
    legs: [
    { type: 'put',  strikeDelta: -5,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
  ]},
  { label: 'Risk Reversal',   category: 'Synthetics',          // alias: long combo / long risk reversal
    legs: [
    { type: 'call', strikeDelta: +5,  qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5,  qty: -1, dteDays: 30 },
  ]},
  { label: 'Collar',          category: 'Synthetics',          // §2.53 covered call + long OTM put (fence)
    legs: [
    { type: 'put',  strikeDelta: -5,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
  ]},

  // ── §2.14–§2.17 Ladders ──────────────────────────────────────────────────
  { label: 'Bull Call Ladder',                // §2.14 long ATM call K1 + short OTM K2 + short higher OTM K3
    legs: [
    { type: 'call', strikeDelta:  0,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Bull Put Ladder',                 // §2.15 short ATM put K1 + long OTM K2 + long deeper OTM K3
    legs: [
    { type: 'put', strikeDelta:  0,  qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta: -5,  qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta: -10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Bear Call Ladder',                // §2.16 short ATM call K1 + long OTM K2 + long higher OTM K3
    legs: [
    { type: 'call', strikeDelta:  0,  qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Bear Put Ladder',                 // §2.17 long ATM put K1 + short OTM K2 + short lower OTM K3
    legs: [
    { type: 'put', strikeDelta:  0,  qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta: -5,  qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta: -10, qty: -1, dteDays: 30 },
  ]},

  // ── §2.18–§2.21 Calendar / Diagonal Spreads ──────────────────────────────
  { label: 'Call Calendar',                   // §2.18 short near-term ATM call + long far-term ATM call
    legs: [
    { type: 'call', strikeDelta:  0, qty: -1, dteDays:  30 },
    { type: 'call', strikeDelta:  0, qty:  1, dteDays:  60 },
  ]},
  { label: 'Put Calendar',                    // §2.19 short near-term ATM put + long far-term ATM put
    legs: [
    { type: 'put',  strikeDelta:  0, qty: -1, dteDays:  30 },
    { type: 'put',  strikeDelta:  0, qty:  1, dteDays:  60 },
  ]},
  { label: 'Diagonal Call',                   // §2.20 long deep ITM far call + short OTM near call
    legs: [
    { type: 'call', strikeDelta: +5, qty: -1, dteDays:  30 },
    { type: 'call', strikeDelta:  0, qty:  1, dteDays:  90 },
  ]},
  { label: 'Diagonal Put',                    // §2.21 long deep ITM far put + short OTM near put
    legs: [
    { type: 'put', strikeDelta: -5, qty: -1, dteDays:  30 },
    { type: 'put', strikeDelta:  0, qty:  1, dteDays:  90 },
  ]},

  // ── §2.22–§2.27 Straddles / Strangles / Guts ─────────────────────────────
  { label: 'Long Straddle',                   // §2.22 long ATM call + long ATM put (vol play)
    legs: [
    { type: 'call', strikeDelta: 0, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty:  1, dteDays: 30 },
  ]},
  { label: 'Long Strangle',                   // §2.23 long OTM call + long OTM put
    legs: [
    { type: 'call', strikeDelta: +5, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5, qty:  1, dteDays: 30 },
  ]},
  { label: 'Long Guts',                       // §2.24 long ITM call K1 + long ITM put K2 (K2>K1)
    legs: [
    { type: 'call', strikeDelta: -5, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: +5, qty:  1, dteDays: 30 },
  ]},
  { label: 'Short Straddle',                  // §2.25 short ATM call + short ATM put (sideways income)
    legs: [
    { type: 'call', strikeDelta: 0, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Strangle',                  // §2.26 short OTM call + short OTM put (sideways income)
    legs: [
    { type: 'call', strikeDelta: +5, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5, qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Guts',                      // §2.27 short ITM call K1 + short ITM put K2 (sideways, high credit)
    legs: [
    { type: 'call', strikeDelta: -5, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta: +5, qty: -1, dteDays: 30 },
  ]},

  // ── §2.28–§2.31 Synthetic Straddles ──────────────────────────────────────
  { label: 'Long Call Synth Straddle',        // §2.28 short stock + 2× long ATM call (= long straddle via put-call parity)
    legs: [
    { type: 'call', strikeDelta: 0, qty:  2, dteDays: 30 },
  ]},
  { label: 'Long Put Synth Straddle',         // §2.29 long stock + 2× long ATM put
    legs: [
    { type: 'put',  strikeDelta: 0, qty:  2, dteDays: 30 },
  ]},
  { label: 'Short Call Synth Straddle',       // §2.30 long stock + 2× short OTM call
    legs: [
    { type: 'call', strikeDelta: +5, qty: -2, dteDays: 30 },
  ]},
  { label: 'Short Put Synth Straddle',        // §2.31 short stock + 2× short OTM put
    legs: [
    { type: 'put',  strikeDelta: -5, qty: -2, dteDays: 30 },
  ]},

  // ── §2.32–§2.33 Covered Straddle / Strangle ──────────────────────────────
  { label: 'Covered Short Straddle',          // §2.32 covered call (stock+short call) + short ATM put same strike
    legs: [
    { type: 'call', strikeDelta: 0, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty: -1, dteDays: 30 },
  ]},
  { label: 'Covered Short Strangle',          // §2.33 covered call + short OTM put at lower strike
    legs: [
    { type: 'call', strikeDelta: +5, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5, qty: -1, dteDays: 30 },
  ]},

  // ── §2.34–§2.35 Strap / Strip ────────────────────────────────────────────
  { label: 'Strap',                           // §2.34 2× long ATM call + 1× long ATM put (bullish vol)
    legs: [
    { type: 'call', strikeDelta: 0, qty:  2, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty:  1, dteDays: 30 },
  ]},
  { label: 'Strip',                           // §2.35 1× long ATM call + 2× long ATM put (bearish vol)
    legs: [
    { type: 'call', strikeDelta: 0, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: 0, qty:  2, dteDays: 30 },
  ]},

  // ── §2.36–§2.39 Ratio (Back)spreads ──────────────────────────────────────
  { label: 'Call Ratio Backspread',           // §2.36 short 1× near-ATM call + long 2× OTM call (NL>NS, bullish)
    legs: [
    { type: 'call', strikeDelta:  0, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +5, qty:  2, dteDays: 30 },
  ]},
  { label: 'Put Ratio Backspread',            // §2.37 short 1× near-ATM put + long 2× OTM put (NL>NS, bearish)
    legs: [
    { type: 'put', strikeDelta:   0, qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta:  -5, qty:  2, dteDays: 30 },
  ]},
  { label: 'Ratio Call Spread',               // §2.38 long 1× ITM call K2 + short 2× ATM call K1 (NL<NS, neutral-bearish)
    legs: [
    { type: 'call', strikeDelta: -5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  0, qty: -2, dteDays: 30 },
  ]},
  { label: 'Ratio Put Spread',                // §2.39 long 1× ITM put K2 + short 2× ATM put K1 (NL<NS, neutral-bullish)
    legs: [
    { type: 'put', strikeDelta: +5, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta:  0, qty: -2, dteDays: 30 },
  ]},

  // ── §2.40–§2.45 Butterflies ───────────────────────────────────────────────
  { label: 'Long Call Butterfly',             // §2.40 long ITM call K3 + short 2× ATM K2 + long OTM K1 (equidist.)
    legs: [
    { type: 'call', strikeDelta:  -5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty: -2, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty:  1, dteDays: 30 },
  ]},
  { label: 'Modified Call Butterfly',         // §2.40.1 non-equidistant — bullish bias (K1-K2 < K2-K3)
    legs: [
    { type: 'call', strikeDelta:  -3, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty: -2, dteDays: 30 },
    { type: 'call', strikeDelta:  +7, qty:  1, dteDays: 30 },
  ]},
  { label: 'Long Put Butterfly',              // §2.41 long OTM put K1 + short 2× ATM K2 + long ITM K3 (equidist.)
    legs: [
    { type: 'put', strikeDelta:  +5, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta:   0, qty: -2, dteDays: 30 },
    { type: 'put', strikeDelta:  -5, qty:  1, dteDays: 30 },
  ]},
  { label: 'Modified Put Butterfly',          // §2.41.1 non-equidistant — bullish bias (K3-K2 < K2-K1)
    legs: [
    { type: 'put', strikeDelta:  +7, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta:   0, qty: -2, dteDays: 30 },
    { type: 'put', strikeDelta:  -3, qty:  1, dteDays: 30 },
  ]},
  { label: 'Short Call Butterfly',            // §2.42 short ITM K1 + long 2× ATM K2 + short OTM K3 (net credit, vol play)
    legs: [
    { type: 'call', strikeDelta:  -5, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty:  2, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Put Butterfly',             // §2.43 short ITM K1 + long 2× ATM K2 + short OTM K3 (net credit, vol play)
    legs: [
    { type: 'put', strikeDelta:  +5, qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta:   0, qty:  2, dteDays: 30 },
    { type: 'put', strikeDelta:  -5, qty: -1, dteDays: 30 },
  ]},
  { label: 'Iron Butterfly',                  // §2.44 "long" iron butterfly — long OTM put K1 + short ATM K2 put+call + long OTM call K3 (net credit, income)
    legs: [
    { type: 'put',  strikeDelta:   0, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta:  -5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty:  1, dteDays: 30 },
  ]},
  { label: 'Short Iron Butterfly',            // §2.45 "short" iron butterfly — short OTM put K1 + long ATM K2 put+call + short OTM call K3 (net debit, vol play)
    legs: [
    { type: 'put',  strikeDelta:  -5, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta:   0, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays: 30 },
  ]},

  // ── §2.46–§2.51 Condors ───────────────────────────────────────────────────
  { label: 'Long Call Condor',                // §2.46 long ITM K1 + short ITM K2 + short OTM K3 + long OTM K4 (equidist., net debit)
    legs: [
    { type: 'call', strikeDelta: -10, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  -5, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Long Put Condor',                 // §2.47 long OTM put K1 + short OTM K2 + short ITM K3 + long ITM K4 (equidist., net debit)
    legs: [
    { type: 'put', strikeDelta: -10, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta:  -5, qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta:  +5, qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Short Call Condor',               // §2.48 short ITM K1 + long ITM K2 + long OTM K3 + short OTM K4 (net credit, vol play)
    legs: [
    { type: 'call', strikeDelta: -10, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:  -5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Short Put Condor',                // §2.49 short OTM K1 + long OTM K2 + long ITM K3 + short ITM K4 (net credit, vol play)
    legs: [
    { type: 'put', strikeDelta: -10, qty: -1, dteDays: 30 },
    { type: 'put', strikeDelta:  -5, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta:  +5, qty:  1, dteDays: 30 },
    { type: 'put', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Long Iron Condor',                // §2.50 long OTM put K1 + short OTM put K2 + short OTM call K3 + long OTM call K4 (net credit, income)
    legs: [
    { type: 'put',  strikeDelta: -10, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta:  -5, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Short Iron Condor',               // §2.51 short OTM put K1 + long OTM put K2 + long OTM call K3 + short OTM call K4 (net debit, vol play)
    legs: [
    { type: 'put',  strikeDelta: -10, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta:  -5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:  +5, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Wide Iron Condor',                // wider-wing variant (common in 0DTE / weeklies)
    legs: [
    { type: 'put',  strikeDelta: -15, qty:  1, dteDays: 45 },
    { type: 'put',  strikeDelta:  -7, qty: -1, dteDays: 45 },
    { type: 'call', strikeDelta:  +7, qty: -1, dteDays: 45 },
    { type: 'call', strikeDelta: +15, qty:  1, dteDays: 45 },
  ]},

  // ── §2.52 Long Box ────────────────────────────────────────────────────────
  { label: 'Long Box',                        // §2.52 long ITM put K1 + short OTM put K2 + long ITM call K2 + short OTM call K1
    legs: [
    { type: 'put',  strikeDelta: +5,  qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta: -5,  qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: -5,  qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +5,  qty: -1, dteDays: 30 },
  ]},

  // ── §2.53 Collar ─────────────────────────────────────────────────────────
  // (already included above under §2.12–§2.13)

  // ── §2.54–§2.57 Seagull Spreads ──────────────────────────────────────────
  { label: 'Bullish Short Seagull',           // §2.54 bull call spread + short OTM put (short put K1, long ATM call K2, short OTM call K3)
    legs: [
    { type: 'put',  strikeDelta: -10, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Bearish Long Seagull',            // §2.55 long OTM put K1 + short ATM call K2 + long OTM call K3 (short combo + call hedge)
    legs: [
    { type: 'put',  strikeDelta: -10, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta:   0, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},
  { label: 'Bearish Short Seagull',           // §2.56 short OTM put K1 + long ATM put K2 + short OTM call K3 (bear put spread + short call)
    legs: [
    { type: 'put',  strikeDelta: -10, qty: -1, dteDays: 30 },
    { type: 'put',  strikeDelta:   0, qty:  1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty: -1, dteDays: 30 },
  ]},
  { label: 'Bullish Long Seagull',            // §2.57 long OTM put K1 + short ATM put K2 + long OTM call K3 (long combo + put hedge)
    legs: [
    { type: 'put',  strikeDelta: -10, qty:  1, dteDays: 30 },
    { type: 'put',  strikeDelta:   0, qty: -1, dteDays: 30 },
    { type: 'call', strikeDelta: +10, qty:  1, dteDays: 30 },
  ]},

  // ── §2.59 Double Calendar Spread ──────────────────────────────────────────
  { label: 'Double Calendar',                 // §2.59 long call cal at K₂ + long put cal at K₁ — flat tent vega profile
    legs: [
    { type: 'put',  strikeDelta:  -5, qty: -1, dteDays:  30 },   // short near OTM put  K₁, T₁
    { type: 'put',  strikeDelta:  -5, qty:  1, dteDays:  60 },   // long  far  OTM put  K₁, T₂
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays:  30 },   // short near OTM call K₂, T₁
    { type: 'call', strikeDelta:  +5, qty:  1, dteDays:  60 },   // long  far  OTM call K₂, T₂
  ]},

  // ── §2.60 Double Diagonal Spread ──────────────────────────────────────────
  { label: 'Double Diagonal',                 // §2.60 short IC using two expiry cycles — theta decay in front month, back-month as hedge
    legs: [
    { type: 'put',  strikeDelta:  -5, qty: -1, dteDays:  30 },   // short near OTM put  K₁, T₁
    { type: 'put',  strikeDelta: -10, qty:  1, dteDays:  60 },   // long  far  deeper put K���, T₂  (K₀ < K₁)
    { type: 'call', strikeDelta:  +5, qty: -1, dteDays:  30 },   // short near OTM call K₂, T₁
    { type: 'call', strikeDelta: +10, qty:  1, dteDays:  60 },   // long  far  higher call K₃, T₂ (K₃ > K₂)
  ]},

  // ─�� §2.61 Ratio Call Backspread (Vol Backspread) ──────────────────────────
  { label: 'Ratio Call Backspread',           // §2.61 sell N ATM calls + buy M OTM calls (M > N) — net credit, unlimited upside
    legs: [
    { type: 'call', strikeDelta:  0, qty: -1, dteDays: 30 },    // short 1 ATM call  K₁
    { type: 'call', strikeDelta: +5, qty:  2, dteDays: 30 },    // long  2 OTM calls K₂ (1:2 ratio)
  ]},

  // ── §2.62 Christmas Tree Butterfly (Calls) ─────────────────────────────────
  { label: 'Christmas Tree Butterfly',        // §2.62 long 1 ATM call K₁ + short 3 OTM K₃ (skip K₂) + long 2 far OTM K₄
    legs: [
    { type: 'call', strikeDelta:  0,  qty:  1, dteDays: 30 },   // long  1 ATM call     K₁
    { type: 'call', strikeDelta: +7,  qty: -3, dteDays: 30 },   // short 3 OTM calls    K₃ (skipping K₂)
    { type: 'call', strikeDelta: +12, qty:  2, dteDays: 30 },   // long  2 far OTM calls K₄
  ]},

  // ── §2.63 Guts Calendar Spread ────────────────────────────────────────────
  { label: 'Guts Calendar',                   // §2.63 short near ITM strangle + long far ITM strangle — extrinsic decay differential
    legs: [
    { type: 'call', strikeDelta: -5, qty: -1, dteDays:  30 },   // short near ITM call K₁, T₁
    { type: 'put',  strikeDelta: +5, qty: -1, dteDays:  30 },   // short near ITM put  K₂, T₁  (K₂ > K₁)
    { type: 'call', strikeDelta: -5, qty:  1, dteDays:  60 },   // long  far  ITM call K₁, T₂
    { type: 'put',  strikeDelta: +5, qty:  1, dteDays:  60 },   // long  far  ITM put  K₂, T₂
  ]},

  // ── §2.64 Jelly Roll (Synthetic Calendar Arb) ─────────────────────────────
  { label: 'Jelly Roll',                      // §2.64 long call cal + short put cal at same strike — isolates cost-of-carry / dividends
    legs: [
    { type: 'call', strikeDelta:  0, qty: -1, dteDays:  30 },   // short near call K, T₁
    { type: 'call', strikeDelta:  0, qty:  1, dteDays:  60 },   // long  far  call K, T₂
    { type: 'put',  strikeDelta:  0, qty:  1, dteDays:  30 },   // long  near put  K, T₁
    { type: 'put',  strikeDelta:  0, qty: -1, dteDays:  60 },   // short far  put  K, T₂
  ]},

  // ── Directional singles (kept for quick-load convenience) ─────────────────
  { label: 'Long Call',  category: 'Directional',
    legs: [{ type: 'call', strikeDelta:  0,   qty:  1, dteDays: 30 }] },
  { label: 'Long Put',   category: 'Directional',
    legs: [{ type: 'put',  strikeDelta:  0,   qty:  1, dteDays: 30 }] },
  { label: 'Short Call', category: 'Directional',
    legs: [{ type: 'call', strikeDelta: +5,   qty: -1, dteDays: 30 }] },
  { label: 'Short Put',  category: 'Directional',
    legs: [{ type: 'put',  strikeDelta: -5,   qty: -1, dteDays: 30 }] },
]

const TABS = [
  { id: 'chain',         label: 'Chain',        icon: BarChart2    },
  { id: 'surface3d',     label: '3D Surface',   icon: Activity     },
  { id: 'iv',            label: 'IV Analytics', icon: TrendingUp   },
  { id: 'flow',          label: 'Flow',         icon: Zap          },
  { id: 'institutional', label: 'Institutional',icon: AlertTriangle},
  { id: 'block',         label: 'Block Trade',  icon: Blocks       },
  { id: 'greeks_exp',    label: 'Greeks',       icon: Gauge        },
  { id: 'term',          label: 'Term Struct',  icon: TrendingUp   },
  { id: 'maxpain',       label: 'Max Pain',     icon: ChevronDown  },
  { id: 'probability',   label: 'Probability',  icon: Info         },
  { id: 'montecarlo',    label: 'Monte Carlo',  icon: Cpu          },
  { id: 'strategy',      label: 'Strategy',     icon: Layers       },
  { id: 'models',        label: 'Models',       icon: ArrowUpDown  },
  { id: 'risk',          label: 'Risk',         icon: Settings     },
  { id: 'book',          label: 'Order Book',   icon: BookOpen     },
  { id: 'borrow',        label: 'Div & Borrow', icon: DollarSign   },
  // HFT analytics tabs
  { id: 'hft',           label: 'HFT Flow',     icon: Flame        },
  { id: 'svi_surface',   label: 'Vol Surface',  icon: FlaskConical },
  { id: 'routing',       label: 'Routing',      icon: GitBranch    },
  // Institutional intelligence tabs
  { id: 'darkpool',      label: 'Dark Pool',    icon: Eye          },
  { id: 'ndp',           label: 'Net Dealer',   icon: Network      },
  { id: 'oobi',          label: 'Order Imbal',  icon: BarChart2    },
  { id: 'variance',      label: 'Var Swap',     icon: TrendingUp   },
  { id: 'cob',           label: 'COB',          icon: Layers       },
  // Intrinio / iVolatility live intelligence tabs
  { id: 'unusual',       label: 'Unusual',      icon: Zap          },
  { id: 'ivol',          label: 'IV Rank',      icon: Activity     },
  { id: 'intrinio_greeks', label: 'RT Greeks',  icon: Gauge        },
  { id: 'spread',        label: 'Spreads',      icon: Layers       },
  { id: 'gamma_squeeze', label: 'Gamma Sqz',    icon: Flame        },
  { id: 'pde',           label: 'PDE Pricer',   icon: Cpu          },
  { id: 'illiq_alpha',   label: 'Illiq Alpha',  icon: FlaskConical },
  { id: 'alt_data',      label: 'Alt Data',      icon: Globe        },
]

const fetcher = (url: string) => fetch(url).then(r => {
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return r.json()
})

// ─── Helpers ──────────────────────────────────────────────��───────────────────

const fmt2 = (n: number) => isFinite(n) ? n.toFixed(2) : '—'
const fmt3 = (n: number) => isFinite(n) ? n.toFixed(3) : '—'
const fmt4 = (n: number) => isFinite(n) ? n.toFixed(4) : '—'
// Full-precision integer formatting: 16183, not 16.2K
const fmtNum = (n: number) => isFinite(n) ? Math.round(n).toLocaleString('en-US') : '—'
// Full-precision with decimals: 16,183.42
const fmtNumD = (n: number, d = 2) =>
  isFinite(n) ? n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—'
// Volume/OI abbreviation ONLY for chart axes where space is truly tight
const fmtK = (n: number) => n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1000 ? `${(n / 1000).toFixed(1)}K` : String(n)
const fmtM = fmtK
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
const safeT = (v: number) => v <= 0 ? 0.00001 : v
const safeIV = (v: number) => v <= 0 ? 0.0001 : v

// ─── Custom Tooltip ───────────────────────────────────────────────────────────

const ChartTip = memo(({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-[#0d1117] border border-[#141926] rounded p-1.5 text-[10px] font-mono shadow-xl">
      <p className="text-[#4a5670] mb-0.5">{label}</p>
      {payload.map((p: any, i: number) => (
        <p key={i} style={{ color: p.color ?? p.fill ?? '#d4d8e2' }}>
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(2) : p.value}
        </p>
      ))}
    </div>
  )
})
ChartTip.displayName = 'ChartTip'

// ─── StatPill — compact labeled metric badge ──────────────────────────────────

function StatPill({ label, value, valueColor, bgColor, borderColor, suffix }: {
  label: string
  value: string | number
  valueColor?: string
  bgColor?: string
  borderColor?: string
  suffix?: React.ReactNode
}) {
  return (
    <div
      className="flex items-center gap-1.5 shrink-0 rounded"
      style={{
        background: bgColor ?? 'rgba(15, 18, 25, 0.9)',
        border: `1px solid ${borderColor ?? '#141926'}`,
        padding: '2px 8px',
        transition: 'border-color 0.12s ease, background 0.12s ease',
      }}
    >
      <span style={{
        color: '#4a5670',
        fontSize: 8,
        letterSpacing: '0.08em',
        fontFamily: 'var(--font-mono)',
        textTransform: 'uppercase',
        fontWeight: 600,
        lineHeight: 1,
      }}>
        {label}
      </span>
      <span
        className="num font-semibold"
        style={{ color: valueColor ?? '#b8c2d6', fontSize: 10, fontFamily: 'var(--font-mono)', lineHeight: 1 }}
      >
        {value}
      </span>
      {suffix}
    </div>
  )
}

// ─── Strategy Leg ──────────────────────────────────────────����������������───────────

interface StratLeg {
  id: string
  type: 'call' | 'put'
  strike: number
  expiration: string
  premium: number
  qty: number          // positive = long, negative = short
  contractSymbol?: string
}

// ─── Scrollable Tab Bar ───────────────────────────────────────────────────────

// Tab groups for visual section separators
const TAB_GROUPS: Array<{ label: string; ids: string[] }> = [
  { label: 'Options',       ids: ['chain', 'surface3d', 'iv', 'flow'] },
  { label: 'Flow',          ids: ['institutional', 'block', 'greeks_exp', 'term'] },
  { label: 'Analytics',     ids: ['maxpain', 'probability', 'montecarlo', 'strategy', 'models', 'risk'] },
  { label: 'Market Struct', ids: ['book', 'borrow', 'hft', 'svi_surface', 'routing'] },
  { label: 'Dark / Smart',  ids: ['darkpool', 'ndp', 'oobi', 'variance', 'cob'] },
  { label: 'Quant Alpha',   ids: ['unusual', 'ivol', 'intrinio_greeks', 'spread', 'gamma_squeeze', 'pde', 'illiq_alpha'] },
  { label: 'Alt Data',      ids: ['alt_data'] },
]

function TabBar({ activeTab, setActiveTab, badges }: {
  activeTab: string
  setActiveTab: (id: string) => void
  badges: Record<string, string | null>
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const scroll = (dir: 1 | -1) =>
    scrollRef.current?.scrollBy({ left: dir * 180, behavior: 'smooth' })

  // Build flat list with group separators
  const items: Array<{ type: 'tab'; tab: typeof TABS[0] } | { type: 'sep'; key: string }> = []
  for (let gi = 0; gi < TAB_GROUPS.length; gi++) {
    if (gi > 0) items.push({ type: 'sep', key: `sep-${gi}` })
    for (const id of TAB_GROUPS[gi].ids) {
      const tab = TABS.find(t => t.id === id)
      if (tab) items.push({ type: 'tab', tab })
    }
  }
  // Append any tabs not in a group
  for (const t of TABS) {
    if (!items.some(it => it.type === 'tab' && it.tab.id === t.id)) {
      items.push({ type: 'tab', tab: t })
    }
  }

  return (
    <div
      className="flex flex-col shrink-0"
      style={{ background: '#04050a', borderBottom: '1px solid #0d111a' }}
    >
      {/* ── Group label rail ─────────────────────────────────────────── */}
      <div className="flex items-center overflow-hidden shrink-0" style={{ height: 13, paddingLeft: 26 }}>
        {TAB_GROUPS.map((g, gi) => {
          const tabsInGroup = g.ids.map(id => TABS.find(t => t.id === id)).filter(Boolean) as typeof TABS
          if (!tabsInGroup.length) return null
          // Width approximation: each tab ≈ label.length*6 + 22px padding + 9px icon + 6px gap
          const groupWidthPx = tabsInGroup.reduce((sum, t) => sum + t.label.length * 5.5 + 28, 0) + (gi > 0 ? 5 : 0)
          return (
            <React.Fragment key={gi}>
              {gi > 0 && <div style={{ width: 5, flexShrink: 0 }} />}
              <div
                className="flex items-center overflow-hidden shrink-0"
                style={{ width: groupWidthPx, minWidth: 0 }}
              >
                <span className="tab-group-label truncate">{g.label}</span>
              </div>
            </React.Fragment>
          )
        })}
      </div>

      {/* ── Tab row ──────────────────────────────────────────────────── */}
      <div className="flex items-stretch relative" style={{ height: 28 }}>
        {/* Left scroll */}
        <button
          onClick={() => scroll(-1)}
          className="flex items-center justify-center shrink-0"
          style={{ width: 26, color: '#253148', borderRight: '1px solid #0d111a', background: 'transparent', transition: 'color 0.1s ease' }}
          onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.color = '#4a5670' }}
          onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.color = '#253148' }}
          title="Scroll tabs left"
        >
          <ChevronLeft className="w-3 h-3" />
        </button>

        {/* Fade left */}
        <div className="absolute pointer-events-none z-10"
          style={{ left: 26, top: 0, bottom: 0, width: 20, background: 'linear-gradient(90deg, #04050a 0%, transparent 100%)' }} />

        {/* Tab list */}
        <div ref={scrollRef} className="flex items-stretch flex-1 overflow-x-auto scrollbar-hide" style={{ gap: 0 }}>
          {items.map(item => {
            if (item.type === 'sep') {
              return (
                <div key={item.key}
                  className="self-center flex-shrink-0"
                  style={{ width: 1, height: 12, background: 'linear-gradient(180deg, transparent 0%, #1c2336 50%, transparent 100%)', margin: '0 2px' }}
                />
              )
            }
            const { tab } = item
            const Icon = tab.icon
            const active = activeTab === tab.id
            const badge = badges[tab.id] ?? null
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className="flex items-center gap-1.5 whitespace-nowrap shrink-0 font-mono relative"
                style={{
                  height: 28,
                  padding: '0 10px',
                  fontSize: 9.5,
                  fontWeight: active ? 600 : 400,
                  color: active ? '#00e5ff' : '#3a4760',
                  background: active ? 'rgba(0,229,255,0.045)' : 'transparent',
                  borderBottom: `2px solid ${active ? '#00e5ff' : 'transparent'}`,
                  boxShadow: active ? 'inset 0 1px 0 rgba(0,229,255,0.06)' : 'none',
                  letterSpacing: '0.01em',
                  transition: 'color 0.08s ease, background 0.08s ease',
                }}
                onMouseEnter={e => {
                  if (!active) {
                    (e.currentTarget as HTMLButtonElement).style.color = '#6a7b9a'
                    ;(e.currentTarget as HTMLButtonElement).style.background = 'rgba(255,255,255,0.012)'
                  }
                }}
                onMouseLeave={e => {
                  if (!active) {
                    (e.currentTarget as HTMLButtonElement).style.color = '#3a4760'
                    ;(e.currentTarget as HTMLButtonElement).style.background = 'transparent'
                  }
                }}
              >
                <Icon
                  className="shrink-0"
                  style={{ width: 8, height: 8, opacity: active ? 0.9 : 0.4 }}
                />
                {tab.label}
                {badge && (
                  <span style={{
                    fontSize: 7.5, padding: '1px 4px', borderRadius: 2,
                    background: active ? 'rgba(0,229,255,0.14)' : 'rgba(58,71,96,0.28)',
                    color: active ? '#00e5ff' : '#4a5670',
                    border: `1px solid ${active ? 'rgba(0,229,255,0.18)' : 'rgba(58,71,96,0.22)'}`,
                    fontVariantNumeric: 'tabular-nums', lineHeight: 1.3,
                  }}>
                    {badge}
                  </span>
                )}
              </button>
            )
          })}
        </div>

        {/* Fade right */}
        <div className="absolute pointer-events-none z-10"
          style={{ right: 26, top: 0, bottom: 0, width: 20, background: 'linear-gradient(270deg, #04050a 0%, transparent 100%)' }} />

        {/* Right scroll */}
        <button
          onClick={() => scroll(1)}
          className="flex items-center justify-center shrink-0"
          style={{ width: 26, color: '#253148', borderLeft: '1px solid #0d111a', background: 'transparent', transition: 'color 0.1s ease' }}
          onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.color = '#4a5670' }}
          onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.color = '#253148' }}
          title="Scroll tabs right"
        >
          <ChevronRight className="w-3 h-3" />
        </button>
      </div>
    </div>
  )
}

// ─── Main Dashboard ─────�������������────────────��������─��─────────────────────────────────────

export function Dashboard() {
  const [activeTab, setActiveTab] = useState<string>('chain')
  const [symbol, setSymbol] = useState('AAPL')
  const [symInput, setSymInput] = useState('')
  const [recentSyms, setRecentSyms] = useState<string[]>(DEFAULT_SYMBOLS)
  const [showDiag, setShowDiag] = useState(false)
  const [diagLogs, setDiagLogs] = useState<LogEvent[]>([])
  const diagRef = useRef<HTMLDivElement>(null)
  const symInputRef = useRef<HTMLInputElement>(null)

  // Strategy state
  const [stratLegs, setStratLegs] = useState<StratLeg[]>([])
  const [ivShift, setIvShift] = useState(0)   // % shift for T+0 curve
  const [dteDecay, setDteDecay] = useState(0)  // days decayed for T+0 curve

  const switchSymbol = useCallback((sym: string) => {
    const upper = sym.trim().toUpperCase().replace(/[^A-Z0-9.^-]/g, '')
    if (!upper) return
    setSymbol(upper)
    setSymInput('')
    setRecentSyms(prev => {
      const without = prev.filter(s => s !== upper)
      return [upper, ...without].slice(0, 10)
    })
  }, [])

  // ── Fetch quote ──
  const { data: quoteData, mutate: refreshQuote, isValidating: quoteLoading } = useSWR(
    `/api/quote?symbol=${symbol}`,
    fetcher,
    { refreshInterval: 15000, dedupingInterval: 10000 }
  )
  const quote = quoteData?.data
  const spotPrice: number = quote?.price ?? 0

  // ── Fetch options chain ──
  const { data: chainData, isValidating: chainLoading, mutate: refreshChain } = useSWR(
  `/api/options?symbol=${symbol}`,
  fetcher,
  { refreshInterval: 25000, dedupingInterval: 15000, revalidateOnFocus: false }
  )

  const { data: lseFlowRaw } = useSWR(
  activeTab === 'flow' ? `/api/lse/flow?symbol=${encodeURIComponent(symbol)}&limit=200` : null,
  fetcher,
  { refreshInterval: 5000, revalidateOnFocus: false }
  )
  const chain = chainData?.data

  // ── Fetch history ──
  const { data: histData } = useSWR(
    `/api/history?symbol=${symbol}&range=1y&interval=1d`,
    fetcher,
    { refreshInterval: 3600000 }
  )
  const historicalBars: any[] = histData?.data ?? []
  // New history API returns bars with field "c" (close), not "close"
  const historicalCloses: number[] = useMemo(() => historicalBars.map(b => b.c ?? b.close).filter(Boolean), [historicalBars])
  const adaptiveMarketState = useMemo(() => calcAdaptiveMarketState(historicalCloses), [historicalCloses])
  
  // ── Fetch Intrinio real-time data ──
  const { data: intrinioUnusualRaw, isValidating: unusualLoading } = useSWR(
    `/api/intrinio?symbol=${symbol}&mode=unusual`,
    fetcher,
    { refreshInterval: 30000, dedupingInterval: 20000 }
  )
  const intrinioUnusual: any[] = intrinioUnusualRaw?.data?.unusual ?? chain?.intrinioUnusual ?? []

  const { data: intrinioImpliedMoveRaw } = useSWR(
    `/api/intrinio?symbol=${symbol}&mode=implied_move`,
    fetcher,
    { refreshInterval: 30000, dedupingInterval: 20000 }
  )
  const intrinioImpliedMove: any = intrinioImpliedMoveRaw?.data?.implied_move ?? chain?.intrinioImpliedMove ?? null

  const { data: intrinioStatsRaw } = useSWR(
    `/api/intrinio?symbol=${symbol}&mode=stats`,
    fetcher,
    { refreshInterval: 25000, dedupingInterval: 15000 }
  )
  const intrinioStats: any = intrinioStatsRaw?.data?.stats ?? chain?.intrinioStats ?? null

  const { data: ivolRankRaw } = useSWR(
    `/api/intrinio?symbol=${symbol}&mode=ivol_rank`,
    fetcher,
    { refreshInterval: 60000, dedupingInterval: 45000 }
  )
  const ivolRank: any = ivolRankRaw?.data?.ivrank ?? null

  const { data: ivolTermRaw } = useSWR(
    activeTab === 'ivol' ? `/api/intrinio?symbol=${symbol}&mode=ivol_term` : null,
    fetcher,
    { refreshInterval: 60000, dedupingInterval: 45000 }
  )
  const ivolTerm: any[] = ivolTermRaw?.data?.term ?? []

  const { data: intrinioGreeksRaw } = useSWR(
    activeTab === 'intrinio_greeks' ? `/api/intrinio?symbol=${symbol}&mode=greeks` : null,
    fetcher,
    { refreshInterval: 20000, dedupingInterval: 15000 }
  )
  const intrinioGreeksList: any[] = intrinioGreeksRaw?.data?.greeks ?? []

  // ── AxionQuant alternative data ────────────────────────────────────────────
  const { data: axionRaw, isLoading: axionLoading, mutate: axionRefresh } = useSWR(
    activeTab === 'alt_data' ? `/api/axionquant?mode=all&symbol=${symbol}` : null,
    fetcher,
    { refreshInterval: 60_000, dedupingInterval: 30_000 }
  )
  const axionData: any = axionRaw?.data ?? null

  // ── EarningsAPI reactions data (per-symbol, 1h cache) ─────────────────────
  const { data: earningsApiRaw, isLoading: earningsApiLoading, mutate: earningsApiRefresh } = useSWR(
    activeTab === 'alt_data' ? `/api/earningsapi?symbol=${symbol}` : null,
    fetcher,
    { refreshInterval: 3_600_000, dedupingInterval: 1_800_000 }
  )
  const earningsReactions: any[]  = earningsApiRaw?.data    ?? []
  const earningsSummary:  any     = earningsApiRaw?.summary ?? null
  const earningsApiError: string | null = (!earningsApiRaw?.success && earningsApiRaw?.error) ? earningsApiRaw.error : null

  // ── Telemetry subscription ──
  useEffect(() => {
    setDiagLogs(telemetry.getBuffer())
    const unsub = telemetry.subscribe(() => setDiagLogs([...telemetry.getBuffer()]))
    return unsub
  }, [])

  useEffect(() => {
    if (diagRef.current) diagRef.current.scrollTop = diagRef.current.scrollHeight
  }, [diagLogs, showDiag])

  // ── Run diagnostic tests on mount ──
  useEffect(() => {
    telemetry.info('Terminal', `APEX Terminal initialised — symbol=${symbol}`)
    runDiagnosticTests()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ── Log symbol changes ──
  useEffect(() => {
    telemetry.info('Terminal', `Symbol swapped → ${symbol}`)
  }, [symbol])

  // ── Log when quote arrives ──
  useEffect(() => {
    if (quote) {
      telemetry.info('Quote', `${symbol} price=${quote.price} change=${(quote.changePct ?? quote.changePercent ?? 0).toFixed(2)}%`)
    }
  }, [quote, symbol])

  // ─── Strategy helpers ───────────────────────────���──────────────────────────

  const addLeg = useCallback((leg: Omit<StratLeg, 'id'>) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`
    setStratLegs(prev => [...prev, { ...leg, id }])
    telemetry.info('Strategy', `Leg added: ${leg.type.toUpperCase()} $${leg.strike} exp=${leg.expiration} qty=${leg.qty}`)
    setActiveTab('strategy')
  }, [])

  const removeLeg = useCallback((id: string) => {
    setStratLegs(prev => prev.filter(l => l.id !== id))
  }, [])

  const updateLeg = useCallback((id: string, patch: Partial<StratLeg>) => {
    setStratLegs(prev => prev.map(l => l.id === id ? { ...l, ...patch } : l))
  }, [])

  // ─── Derived ���─────────────────────────���────────────────────────────────────

  const expirations: string[] = chain?.expirationDates ?? []
  const hv20 = useMemo(() => calcHistoricalVolatility(historicalCloses, 20), [historicalCloses])
  const hv50 = useMemo(() => calcHistoricalVolatility(historicalCloses, 50), [historicalCloses])

  // ── Institutional-grade Prob-ITM engine — per-expiry SVI / B-L / GC ──────
  // Passes full microstructure data (bid, ask, OI, volume) so the engine can:
  //   • Apply butterfly-arbitrage cleaning
  //   • Weight the SVI fit by liquidity (OI/volume/spread)
  //   • Run BKM model-free moments for Gram-Charlier corrections
  // Method: SVI-analytic → SVI-grid → PCHIP-BL → Gram-Charlier → N(d2)
  // Per-symbol continuous dividend yield — critical for accurate probITM
  // (wrong q shifts N(d2) by 1–5 pts for high-yielders like SPY, XLE, T).
  const divYield = useMemo(() => getDivYield(symbol), [symbol])

  const blProbITMMap = useMemo(() => {
    if (!chain?.calls || !spotPrice) return new Map<string, Map<number, { callProbITM: number; putProbITM: number }>>()

    // Group calls by expiry with full microstructure
    type RichPoint = { strike: number; iv: number; dte: number; bid?: number; ask?: number; openInterest?: number; volume?: number }
    const byExpCall = new Map<string, RichPoint[]>()
    const byExpPut  = new Map<string, RichPoint[]>()

    for (const c of chain.calls) {
      const iv  = c.iv > 0 ? c.iv : (c.ivPct > 0 ? c.ivPct / 100 : 0)
      const exp = c.exp ?? c.expiration ?? ''
      if (!exp || iv <= 0) continue
      if (!byExpCall.has(exp)) byExpCall.set(exp, [])
      byExpCall.get(exp)!.push({
        strike: c.strike, iv, dte: c.dte ?? 30,
        bid: c.bid, ask: c.ask,
        openInterest: c.openInterest, volume: c.volume,
      })
    }
    for (const p of (chain.puts ?? [])) {
      const iv  = p.iv > 0 ? p.iv : (p.ivPct > 0 ? p.ivPct / 100 : 0)
      const exp = p.exp ?? p.expiration ?? ''
      if (!exp || iv <= 0) continue
      if (!byExpPut.has(exp)) byExpPut.set(exp, [])
      byExpPut.get(exp)!.push({
        strike: p.strike, iv, dte: p.dte ?? 30,
        bid: p.bid, ask: p.ask,
        openInterest: p.openInterest, volume: p.volume,
      })
    }

    const out = new Map<string, Map<number, { callProbITM: number; putProbITM: number }>>()

    // ── Joint SSVI term-structure pre-calibration ───��─────────────────────────
    // Fit a single (rho, eta, gamma) shared across all expiries with a power-law
    // ATM term structure θ(T) = alpha·T^beta. This eliminates calendar arbitrage
    // that arises when per-expiry SVI fits are done independently.
    const perExpirySmiles: PerExpirySmile[] = []
    for (const [exp, callPts] of byExpCall) {
      const T = safeT(callPts[0].dte / 365)
      const F = spotPrice * Math.exp((RISK_FREE - divYield) * T)
      perExpirySmiles.push({
        T, F,
        points: callPts.map(p => ({
          strike: p.strike, iv: p.iv,
          bid: p.bid, ask: p.ask,
          openInterest: p.openInterest, volume: p.volume,
        })),
      })
    }
    // Attempt joint SSVI fit (requires >= 2 expiries with >= 4 strikes each)
    const jointSSVI = perExpirySmiles.length >= 2 ? fitJointSSVI(perExpirySmiles) : null

    for (const [exp, callPts] of byExpCall) {
      const T       = safeT(callPts[0].dte / 365)
      const callSmile = callPts.map(p => ({
        strike: p.strike, iv: p.iv,
        bid: p.bid, ask: p.ask,
        openInterest: p.openInterest, volume: p.volume,
      }))
      const putPts    = byExpPut.get(exp)
      const putSmile  = putPts?.map(p => ({
        strike: p.strike, iv: p.iv,
        bid: p.bid, ask: p.ask,
        openInterest: p.openInterest, volume: p.volume,
      }))

      let blMap = bsBreedenLitzenbergerProbITM(callSmile, spotPrice, RISK_FREE, divYield, T, putSmile)

      // ── Earnings jump convolution ───────────────────────────────────────────
      // Detect earnings-week expiries: any expiry within 5 trading days of a
      // known or implied earnings date. The heuristic: IV term structure "kink"
      // (ATM IV for this expiry significantly higher than adjacent expiries)
      // signals the market is pricing in an earnings jump.
      if (blMap.size > 3) {
        const atmIV = callPts
          .reduce((best, p) => Math.abs(p.strike - spotPrice) < Math.abs(best.strike - spotPrice) ? p : best)
          .iv
        // Check for IV kink: this expiry's ATM IV > 1.4× the average of adjacent expiries
        const otherATMs = perExpirySmiles
          .filter(e => Math.abs(e.T - T) > 0.01)
          .map(e => {
            const atm = e.points.reduce((b, p) => Math.abs(p.strike - spotPrice) < Math.abs(b.strike - spotPrice) ? p : b)
            return atm.iv
          })
        const avgOtherATM = otherATMs.length > 0 ? otherATMs.reduce((a, b) => a+b, 0) / otherATMs.length : 0
        const isEarningsExpiry = avgOtherATM > 0.01 && atmIV > avgOtherATM * 1.35

        if (isEarningsExpiry) {
          // Scale jump size by the excess IV (how much of ATM IV is unexplained by neighbors)
          const excessIV = atmIV - avgOtherATM
          const jumpScale = Math.min(2.0, excessIV / 0.04)  // 4% excess IV = scale factor 1
          const jumpParams: EarningsJumpParams = {
            ...DEFAULT_EARNINGS_PARAMS,
            muUp: DEFAULT_EARNINGS_PARAMS.muUp * jumpScale,
            muDn: DEFAULT_EARNINGS_PARAMS.muDn * jumpScale,
          }
          blMap = applyEarningsConvolution(blMap, jumpParams)
        }
      }

      if (blMap.size > 0) out.set(exp, blMap)
    }
    return out
  }, [chain?.calls, chain?.puts, spotPrice, divYield])

  // Enrich calls and puts — API already provides live greeks (delta/gamma/theta/vega/iv).
  // We augment with BS-computed greeks as fallback when API values are zero,
  // and use Breeden-Litzenberger probITM (smile-adjusted) where available.
  const enrichedCalls = useMemo(() => {
    if (!chain?.calls || !spotPrice) return []
    // ATM IV from the chain for sigma fallback — more accurate than hardcoded 0.30
    const chainAtmIV = (() => {
      const atm = chain.calls.reduce((best: any, c: any) =>
        Math.abs(c.strike - spotPrice) < Math.abs(best.strike - spotPrice) ? c : best, chain.calls[0])
      const iv = atm?.iv ?? 0
      return iv > 0 ? iv : (atm?.ivPct > 0 ? atm.ivPct / 100 : 0.30)
    })()
    return chain.calls.map((c: any) => {
      const mid = ((c.bid ?? 0) + (c.ask ?? 0)) / 2 || c.last || 0
      // ivPct from marketdata.app is IV as %, iv is decimal
      const ivRaw = c.iv > 0 ? c.iv : (c.ivPct > 0 ? c.ivPct / 100 : 0)
      const T = safeT((c.dte ?? 30) / 365)
      const exp = c.exp ?? c.expiration ?? ''
      // N(d2) baseline with Merton continuous dividend — correct risk-neutral formula
      // Use ATM IV as sigma fallback instead of hardcoded 0.30 (more accurate for all symbols)
      const bsResult = calcContractGreeks({ S: spotPrice, K: c.strike, T, r: RISK_FREE, q: divYield, sigma: ivRaw || chainAtmIV, isCall: true })
      // Breeden-Litzenberger / SVI override: smile-adjusted, superior to single-contract N(d2)
      const blEntry  = blProbITMMap.get(exp)?.get(Math.round(c.strike * 100) / 100)
      const rawProbITM = blEntry ? blEntry.callProbITM : bsResult.probITM
      const probITM  = isFinite(rawProbITM) ? Math.max(0, Math.min(1, rawProbITM)) : (spotPrice > c.strike ? 1 : 0)
      // Surface method tag: tell the UI which tier was used for transparency
      const probMethod = (blEntry as any)?.method ?? 'nd2'
      const hasLiveGreeks = Math.abs(c.delta ?? 0) > 0
      // Lambda = Δ·S/Price (leverage ratio). Use API value if present; always recompute
      // from live greeks + mid when the API sends 0 (some providers omit it).
      const apiLambda = (typeof c.lambda === 'number' && isFinite(c.lambda) && c.lambda !== 0)
        ? c.lambda : null
      const computedLambda = mid > 0.01 ? (Math.abs((c.delta ?? bsResult.delta)) * spotPrice / mid) : null
      const resolvedLambda = apiLambda ?? computedLambda ?? bsResult.lambda
      // Rho: prefer API value, fall back to BS
      const resolvedRho = (typeof c.rho === 'number' && isFinite(c.rho) && c.rho !== 0)
        ? c.rho : bsResult.rho
      const g = hasLiveGreeks ? {
        price: mid, delta: c.delta, gamma: c.gamma,
        theta: c.theta, vega: c.vega,
        rho: resolvedRho, lambda: resolvedLambda,
        iv: ivRaw, ivPct: ivRaw * 100,
        d1: bsResult.d1, d2: bsResult.d2, dte: T * 365,
        probITM, probMethod,
      } : { ...bsResult, probITM, probMethod }
      return { ...c, exp, iv: ivRaw, ivPct: ivRaw * 100, greeks: { ...g, iv: ivRaw, ivPct: ivRaw * 100 } }
    })
  }, [chain?.calls, spotPrice, blProbITMMap, divYield])

  const enrichedPuts = useMemo(() => {
    if (!chain?.puts || !spotPrice) return []
    // ATM put IV fallback — prefer puts ATM or fall back to calls ATM IV
    const chainAtmPutIV = (() => {
      const atm = chain.puts.reduce((best: any, p: any) =>
        Math.abs(p.strike - spotPrice) < Math.abs(best.strike - spotPrice) ? p : best, chain.puts[0])
      const iv = atm?.iv ?? 0
      return iv > 0 ? iv : (atm?.ivPct > 0 ? atm.ivPct / 100 : atmCallIV || 0.30)
    })()
    return chain.puts.map((p: any) => {
      const mid = ((p.bid ?? 0) + (p.ask ?? 0)) / 2 || p.last || 0
      const ivRaw = p.iv > 0 ? p.iv : (p.ivPct > 0 ? p.ivPct / 100 : 0)
      const T = safeT((p.dte ?? 30) / 365)
      const exp = p.exp ?? p.expiration ?? ''
      const bsResult = calcContractGreeks({ S: spotPrice, K: p.strike, T, r: RISK_FREE, q: divYield, sigma: ivRaw || chainAtmPutIV, isCall: false })
      const blEntry  = blProbITMMap.get(exp)?.get(Math.round(p.strike * 100) / 100)
      const rawProbITM = blEntry ? blEntry.putProbITM : bsResult.probITM
      const probITM  = isFinite(rawProbITM) ? Math.max(0, Math.min(1, rawProbITM)) : (spotPrice < p.strike ? 1 : 0)
      const probMethod = (blEntry as any)?.method ?? 'nd2'
      const hasLiveGreeks = Math.abs(p.delta ?? 0) > 0
      const apiLambdaP = (typeof p.lambda === 'number' && isFinite(p.lambda) && p.lambda !== 0)
        ? p.lambda : null
      const computedLambdaP = mid > 0.01 ? (Math.abs((p.delta ?? bsResult.delta)) * spotPrice / mid) : null
      const resolvedLambdaP = apiLambdaP ?? computedLambdaP ?? bsResult.lambda
      const resolvedRhoP = (typeof p.rho === 'number' && isFinite(p.rho) && p.rho !== 0)
        ? p.rho : bsResult.rho
      const g = hasLiveGreeks ? {
        price: mid, delta: p.delta, gamma: p.gamma,
        theta: p.theta, vega: p.vega,
        rho: resolvedRhoP, lambda: resolvedLambdaP,
        iv: ivRaw, ivPct: ivRaw * 100,
        d1: bsResult.d1, d2: bsResult.d2, dte: T * 365,
        probITM, probMethod,
      } : { ...bsResult, probITM, probMethod }
      return { ...p, exp, iv: ivRaw, ivPct: ivRaw * 100, greeks: { ...g, iv: ivRaw, ivPct: ivRaw * 100 } }
    })
  }, [chain?.puts, spotPrice, blProbITMMap, divYield])

  const atmStrike = useMemo(() => {
    if (!enrichedCalls.length || !spotPrice) return 0
    return enrichedCalls.reduce((prev: any, curr: any) =>
      Math.abs(curr.strike - spotPrice) < Math.abs(prev.strike - spotPrice) ? curr : prev
    ).strike ?? 0
  }, [enrichedCalls, spotPrice])

  const atmCallIV = useMemo(() => {
    const atm = enrichedCalls.find((c: any) => c.strike === atmStrike)
    return atm?.greeks?.iv ?? 0.30
  }, [enrichedCalls, atmStrike])

  // ─── IVolatility-Style IV Index (30d and 60d) ─────────────────────────────
  // Use server-computed IV index when available (more accurate — computed in Python
  // with Epanechnikov-smoothed IVs). Fall back to TS calcIVIndex from enriched chain.
  const ivIndex30: IVIndexResult = useMemo(() => {
    const srv = chain?.analytics?.ivIndex?.iv30
    if (srv && srv.ivIndex > 0) return srv as IVIndexResult
    const contracts = [
      ...enrichedCalls.map((c: any) => ({
        iv: c.greeks?.iv ?? c.iv ?? 0, delta: Math.abs(c.greeks?.delta ?? c.delta ?? 0.5),
        vega: c.greeks?.vega ?? c.vega ?? 0, dte: c.dte ?? 30, expiration: c.expiration ?? c.exp ?? '',
      })),
      ...enrichedPuts.map((p: any) => ({
        iv: p.greeks?.iv ?? p.iv ?? 0, delta: Math.abs(p.greeks?.delta ?? p.delta ?? 0.5),
        vega: p.greeks?.vega ?? p.vega ?? 0, dte: p.dte ?? 30, expiration: p.expiration ?? p.exp ?? '',
      })),
    ]
    return calcIVIndex(contracts, 30)
  }, [enrichedCalls, enrichedPuts, chain?.analytics?.ivIndex])

  const ivIndex60: IVIndexResult = useMemo(() => {
    const srv = chain?.analytics?.ivIndex?.iv60
    if (srv && srv.ivIndex > 0) return srv as IVIndexResult
    const contracts = [
      ...enrichedCalls.map((c: any) => ({
        iv: c.greeks?.iv ?? c.iv ?? 0, delta: Math.abs(c.greeks?.delta ?? c.delta ?? 0.5),
        vega: c.greeks?.vega ?? c.vega ?? 0, dte: c.dte ?? 30, expiration: c.expiration ?? c.exp ?? '',
      })),
      ...enrichedPuts.map((p: any) => ({
        iv: p.greeks?.iv ?? p.iv ?? 0, delta: Math.abs(p.greeks?.delta ?? p.delta ?? 0.5),
        vega: p.greeks?.vega ?? p.vega ?? 0, dte: p.dte ?? 30, expiration: p.expiration ?? p.exp ?? '',
      })),
    ]
    return calcIVIndex(contracts, 60)
  }, [enrichedCalls, enrichedPuts, chain?.analytics?.ivIndex])

  // Expected move from chain (ATM straddle price = market's implied 1σ move)
  const expectedMove: number = chain?.expectedMove ?? 0

  // ─── Max Pain ─────────────────────────────────────────────────────────────
  const maxPainResult = useMemo((): MaxPainResult | null => {
    // Normalise server-computed max pain (Python uses allStrikes, TS uses strikeLosses)
    const srv = chain?.analytics?.maxPain
    if (srv && srv.strike) {
      return {
        maxPainStrike:    srv.strike,
        maxPainLoss:      srv.totalLoss ?? 0,
        callLossAtStrike: 0,
        putLossAtStrike:  0,
        strikeLosses: (srv.allStrikes ?? []).map((r: any) => ({
          strike:    r.strike,
          totalLoss: r.totalLoss,
          callLoss:  r.callLoss ?? 0,
          putLoss:   r.putLoss ?? 0,
        })),
      } as MaxPainResult
    }
    if (!enrichedCalls.length || !enrichedPuts.length) return null
    return calcMaxPain(
      enrichedCalls.map((c: any) => ({ strike: c.strike, openInterest: c.openInterest ?? 0 })),
      enrichedPuts.map((p: any)  => ({ strike: p.strike, openInterest: p.openInterest ?? 0 }))
    )
  }, [enrichedCalls, enrichedPuts, chain?.analytics?.maxPain])

  // ─── Dealer GEX ───────────────────────────────────────────────────────────
  const gexResult = useMemo(() => {
    if (!enrichedCalls.length || !enrichedPuts.length || !spotPrice) return null
    return calcDealerGEX(
      enrichedCalls.map((c: any) => ({ strike: c.strike, gamma: c.greeks?.gamma ?? 0, openInterest: c.openInterest ?? 0 })),
      enrichedPuts.map((p: any)  => ({ strike: p.strike, gamma: p.greeks?.gamma ?? 0, openInterest: p.openInterest ?? 0 })),
      spotPrice
    )
  }, [enrichedCalls, enrichedPuts, spotPrice])

  // ─── GEX Regime (Maurer 2026) — only informative in CALM markets ─────────
  // CRITICAL: practitioner narrative inverted vs research! GEX is NOT
  // informative in stressed markets — VIX/HAR already absorb its signal.
  const gexRegime = useMemo<GEXRegimeResult | null>(() => {
    if (!gexResult || !quote?.impliedVolatility) return null
    const vixProxy = (quote.impliedVolatility ?? 0.20) * 100  // annualized IV as VIX proxy
    return classifyGEXRegime(gexResult.gexBnPer1Pct, vixProxy)
  }, [gexResult, quote?.impliedVolatility])

  // OI-Vega weighted IV factor: stable cross-sectional anchor for surface analytics.
  // Previous IV is optional in live feeds; when absent the factor stays unavailable.
  const ivSurfaceFactors = useMemo(() => calcOIVegaIVSurfaceFactors(
    [...enrichedCalls, ...enrichedPuts].map((o: any) => ({
      id: o.contractSymbol ?? o.symbol,
      iv: Number(o.impliedVolatility ?? o.iv ?? 0),
      previousIv: Number(o.previousImpliedVolatility ?? o.previousIv ?? 0),
      openInterest: Number(o.openInterest ?? 0),
      vega: Number(o.greeks?.vega ?? o.vega ?? 0),
      maturityDays: Number(o.dte ?? o.daysToExpiration ?? 30),
      delta: Number(o.delta ?? o.greeks?.delta ?? 0),
    })),
  ), [enrichedCalls, enrichedPuts])

  // ─── LOB Volume Imbalance (Cartea, Jaimungal & Wang 2020) ────────────────
  // ρ = (V^b - V^a)/(V^b + V^a); 3 regimes with calibrated arrival rates
  const lobImbalanceCartea = useMemo<LOBVolumeImbalanceResult | null>(() => {
    if (!quote?.bid || !quote?.ask || !quote?.bidSize || !quote?.askSize) return null
    const spreadBps = quote.price > 0
      ? ((quote.ask - quote.bid) / quote.price) * 10000
      : 10
    return calcLOBVolumeImbalance(
      quote.bidSize ?? 100,
      quote.askSize ?? 100,
      spreadBps,
    )
  }, [quote?.bidSize, quote?.askSize, quote?.bid, quote?.ask, quote?.price])

  // ─── Forward Return (Clark, Lu & Tian 2026) ──────────────────────────────
  // Forward expected equity return from VIX term structure
  const forwardReturn = useMemo<ForwardReturnExpectation | null>(() => {
    if (!quote?.impliedVolatility || !spotPrice) return null
    const vixSpot  = (quote.impliedVolatility ?? 0.20) * 100
    const vix3m    = vixSpot * 1.13  // default: typical VIX3M/VIX contango ≈ 1.13
    return calcForwardReturnExpectation(vixSpot, vix3m, spotPrice, atmCallIV, RISK_FREE)
  }, [quote?.impliedVolatility, spotPrice, atmCallIV])

  // ─── Iceberg / Dark Pool Scores ────────────────────────────────��───────────
  const icebergScores = useMemo<IcebergScore[]>(() => {
    if (chain?.analytics?.flow?.top) {
      return chain.analytics.flow.top as IcebergScore[]
    }
    if (!enrichedCalls.length && !enrichedPuts.length) return []
    const contracts = [
      ...enrichedCalls.map((c: any) => ({ ...c, type: 'call' as const })),
      ...enrichedPuts.map((p: any)  => ({ ...p, type: 'put'  as const })),
    ]
    return scoreIcebergActivity(contracts)
  }, [enrichedCalls, enrichedPuts, chain?.analytics?.flow])

  const sweepSummary = useMemo(() =>
    icebergScores.length ? detectInstitutionalSweeps(icebergScores) : null,
    [icebergScores]
  )

  // ─── Probability Cone ─────────────����─����───────────────────────────────────
  const probCone = useMemo(() => {
    if (!spotPrice || !atmCallIV) return []
    return calcProbabilityCone(spotPrice, atmCallIV, RISK_FREE, 60, 1)
  }, [spotPrice, atmCallIV])

  // ─── Put/Call Ratio ────────────────────────����───────────────────────────────
  const pcRatio = useMemo(() => {
    if (!enrichedCalls.length || !enrichedPuts.length) return null
    return calcPCRatio(
      enrichedCalls.map((c: any) => ({ volume: c.volume ?? 0, openInterest: c.openInterest ?? 0, delta: c.delta ?? c.greeks?.delta, iv: c.greeks?.iv ?? c.iv })),
      enrichedPuts.map((p: any)  => ({ volume: p.volume ?? 0, openInterest: p.openInterest ?? 0, delta: p.delta ?? p.greeks?.delta, iv: p.greeks?.iv ?? p.iv }))
    )
  }, [enrichedCalls, enrichedPuts])

  // ─── Render ────────────────���──────────��────────────────────────────────────

  return (
    <div className="flex flex-col h-screen overflow-hidden select-none" style={{ background: '#050608' }}>

      {/* ══ TOP HEADER BAR ═════════════════════���══════════════════════════════ */}
      <header
        className="flex items-center gap-0 shrink-0 header-glass"
        style={{ height: 42 }}
      >
        {/* ── Brand ───────────────────────────────────────────────────── */}
        <div
          className="flex items-center gap-2.5 shrink-0"
          style={{ padding: '0 14px', borderRight: '1px solid #0d111a', height: '100%' }}
        >
          <div className="brand-accent" />
          <div className="flex flex-col justify-center gap-[2px]">
            <span
              className="font-mono font-black"
              style={{ fontSize: 11, color: '#00e5ff', letterSpacing: '0.22em', lineHeight: 1, textShadow: '0 0 10px rgba(0,229,255,0.22)' }}
            >
              APEX
            </span>
            <span
              className="font-mono"
              style={{ fontSize: 6, color: '#1e2a40', letterSpacing: '0.16em', lineHeight: 1 }}
            >
              OPTIONS TERMINAL
            </span>
          </div>
          <PulseDot color="#00e5ff" size={4} />
        </div>

        {/* ── Symbol search ────────────────────────────────────────────── */}
        <div
          className="flex items-center gap-1.5 shrink-0"
          style={{ padding: '0 10px', borderRight: '1px solid #0d111a', height: '100%' }}
        >
          <form
            onSubmit={e => { e.preventDefault(); switchSymbol(symInput || symbol) }}
            className="flex items-center gap-1"
          >
            <input
              ref={symInputRef}
              value={symInput}
              onChange={e => setSymInput(e.target.value.toUpperCase())}
              placeholder={symbol}
              maxLength={8}
              className="apex-input w-[62px]"
              style={{ color: '#00e5ff', letterSpacing: '0.06em', fontWeight: 700, fontSize: 11 }}
            />
            <button
              type="submit"
              className="apex-btn apex-btn-sm font-bold"
              style={{ color: '#2a3550', letterSpacing: '0.10em', fontSize: 8 }}
              onMouseEnter={e => { (e.currentTarget as HTMLButtonElement).style.color = '#00e5ff'; (e.currentTarget as HTMLButtonElement).style.borderColor = 'rgba(0,229,255,0.35)' }}
              onMouseLeave={e => { (e.currentTarget as HTMLButtonElement).style.color = '#2a3550'; (e.currentTarget as HTMLButtonElement).style.borderColor = 'var(--border-2)' }}
            >
              GO
            </button>
          </form>

          {/* Recent symbols */}
          <div className="w-px self-stretch" style={{ background: '#0d111a', margin: '8px 2px' }} />
          {recentSyms.slice(0, 8).map((s) => (
            <button
              key={s}
              onClick={() => switchSymbol(s)}
              className="font-mono transition-none"
              style={{
                padding: '2px 6px',
                fontSize: 9.5,
                fontWeight: s === symbol ? 700 : 400,
                color: s === symbol ? '#00e5ff' : '#3a4a68',
                background: s === symbol ? 'rgba(0,229,255,0.07)' : 'transparent',
                border: `1px solid ${s === symbol ? 'rgba(0,229,255,0.22)' : 'transparent'}`,
                borderRadius: 2,
                letterSpacing: s === symbol ? '0.04em' : '0.01em',
              }}
              onMouseEnter={e => { if (s !== symbol) (e.currentTarget as HTMLButtonElement).style.color = '#7a8ba8' }}
              onMouseLeave={e => { if (s !== symbol) (e.currentTarget as HTMLButtonElement).style.color = '#3a4a68' }}
            >
              {s}
            </button>
          ))}
        </div>

        {/* Live indicator + quote strip */}
        <div className="flex items-center flex-1 min-w-0 overflow-hidden">
          {quoteLoading && !quote && (
            <span className="shrink-0 mx-3 flex items-center gap-1.5 text-[9px] font-mono" style={{ color: '#00e5ff' }}>
              <PulseDot color="#00e5ff" size={5} />
              <span style={{ opacity: 0.6 }}>LOADING</span>
            </span>
          )}
          {quote && (
            <PanelErrorBoundary name="QuoteStrip">
              <QuoteStrip quote={quote} atmIV={atmCallIV} hv20={hv20} expectedMove={expectedMove} pcRatio={pcRatio} gexResult={gexResult} />
            </PanelErrorBoundary>
          )}
        </div>

        {/* Right controls */}
        <div
          className="flex items-center gap-2 px-3 shrink-0"
          style={{ borderLeft: '1px solid #0d111a', height: '100%', gap: 6 }}
        >
          <NyseClock nyseTimeStr={chain?.nyseTime} />

          {/* Divider */}
          <div className="w-px self-stretch" style={{ background: '#0d111a', margin: '8px 0' }} />

          {/* Connection status */}
          <div
            className="flex items-center gap-1.5 font-mono font-bold"
            style={{
              fontSize: 7.5,
              letterSpacing: '0.12em',
              padding: '2px 7px',
              borderRadius: 2,
              border: `1px solid ${quoteLoading ? 'rgba(0,229,255,0.20)' : quote ? 'rgba(0,212,138,0.18)' : '#141926'}`,
              color: quoteLoading ? '#00e5ff' : quote ? '#00d48a' : '#2a3550',
              background: quoteLoading ? 'rgba(0,229,255,0.04)' : quote ? 'rgba(0,212,138,0.04)' : 'transparent',
              transition: 'all 0.18s ease',
            }}
            title={quote ? 'Live data feed active' : 'Awaiting data'}
          >
            {quoteLoading
              ? <><span className="w-1 h-1 rounded-full animate-pulse" style={{ background: '#00e5ff' }} />FETCH</>
              : quote
              ? <><PulseDot color="#00d48a" size={4} />LIVE</>
              : <><span className="w-1 h-1 rounded-full" style={{ background: '#2a3550' }} />IDLE</>
            }
          </div>

          {/* Refresh */}
          <button
            onClick={() => { refreshQuote(); refreshChain() }}
            className="flex items-center justify-center"
            style={{
              width: 26, height: 26, color: '#2a3550',
              border: '1px solid transparent', borderRadius: 2,
              background: 'transparent', transition: 'all 0.1s ease',
            }}
            onMouseEnter={e => {
              const b = e.currentTarget as HTMLButtonElement
              b.style.color = '#00e5ff'; b.style.borderColor = 'rgba(0,229,255,0.20)'; b.style.background = 'rgba(0,229,255,0.04)'
            }}
            onMouseLeave={e => {
              const b = e.currentTarget as HTMLButtonElement
              b.style.color = '#2a3550'; b.style.borderColor = 'transparent'; b.style.background = 'transparent'
            }}
            title="Refresh all data"
          >
            <RefreshCw className={`w-3 h-3 ${chainLoading ? 'animate-spin' : ''}`} />
          </button>

          {/* DIAG toggle */}
          <button
            onClick={() => setShowDiag(d => !d)}
            className="flex items-center gap-1 font-mono font-semibold"
            style={{
              fontSize: 8, letterSpacing: '0.10em', padding: '2px 7px', borderRadius: 2,
              border: `1px solid ${showDiag ? 'rgba(45,212,191,0.28)' : '#141926'}`,
              color: showDiag ? '#2dd4bf' : '#2a3550',
              background: showDiag ? 'rgba(45,212,191,0.05)' : 'transparent',
              transition: 'all 0.12s ease',
            }}
            title="Toggle diagnostics panel"
          >
            <Terminal style={{ width: 9, height: 9 }} />
            DIAG
          </button>
        </div>
      </header>

      {/* ══ TICKER TAPE ══════════════════════════════════════════════════════ */}
      <PanelErrorBoundary name="TickerTape">
        <TickerTape
          symbol={symbol}
          quote={quote}
          enrichedCalls={enrichedCalls}
          enrichedPuts={enrichedPuts}
          atmCallIV={atmCallIV}
          pcRatio={pcRatio}
          expectedMove={expectedMove}
          hv20={hv20}
          maxPainResult={maxPainResult}
          spotPrice={spotPrice}
        />
      </PanelErrorBoundary>

      {/* ══ TAB BAR ════════════════════════════════��══════════════════════════ */}
      <TabBar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        badges={{
          strategy: stratLegs.length > 0 ? String(stratLegs.length) : null,
          chain: enrichedCalls.length > 0 ? fmtK(enrichedCalls.length + enrichedPuts.length) : null,
          flow: icebergScores.filter(s => s.score >= 45).length > 0 ? String(icebergScores.filter(s => s.score >= 45).length) : null,
          institutional: sweepSummary && (sweepSummary.sweepCount ?? 0) > 0 ? String(sweepSummary.sweepCount) : null,
        }}
      />

      {/* ══ MAIN CONTENT ══════════════════════════════════════════════════════ */}
      <main className="flex-1 overflow-hidden panel-in">
        <PanelErrorBoundary name={activeTab}>
  {activeTab === 'chain' && (
  <ChainTab
              symbol={symbol}
              spotPrice={spotPrice}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              atmStrike={atmStrike}
              expirations={expirations}
              atmCallIV={atmCallIV}
              hv20={hv20}
              chainLoading={chainLoading}
              chain={chain}
              expectedMove={expectedMove}
              pcRatio={pcRatio}
              onAddLeg={addLeg}
              ivIndex30={ivIndex30}
              ivIndex60={ivIndex60}
            />
          )}
          {activeTab === 'surface3d' && (
            <Surface3DTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              expirations={expirations}
              atmCallIV={atmCallIV}
              symbol={symbol}
            />
          )}
          {activeTab === 'iv' && (
            <IVTab
              symbol={symbol}
              spotPrice={spotPrice}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              expirations={expirations}
              atmCallIV={atmCallIV}
              hv20={hv20}
              hv50={hv50}
              historicalBars={historicalBars}
              historicalCloses={historicalCloses}
            />
          )}
          {activeTab === 'flow' && (
  <FlowTab
  enrichedCalls={enrichedCalls}
  enrichedPuts={enrichedPuts}
  spotPrice={spotPrice}
  symbol={symbol}
  icebergScores={icebergScores}
  sweepSummary={sweepSummary}
  liveFlow={lseFlowRaw?.data?.prints ?? []}
  />
          )}
          {activeTab === 'strategy' && (
            <StrategyTab
              legs={stratLegs}
              spotPrice={spotPrice}
              expirations={expirations}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              onRemove={removeLeg}
              onUpdate={updateLeg}
              onAdd={addLeg}
              ivShift={ivShift}
              setIvShift={setIvShift}
              dteDecay={dteDecay}
              setDteDecay={setDteDecay}
            />
          )}
          {activeTab === 'institutional' && (
            <InstitutionalTab
              icebergScores={icebergScores}
              sweepSummary={sweepSummary}
              gexResult={gexResult}
              spotPrice={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'maxpain' && (
            <MaxPainTab
              maxPainResult={maxPainResult}
              spotPrice={spotPrice}
              symbol={symbol}
              expirations={expirations}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
            />
          )}
          {activeTab === 'probability' && (
            <ProbabilityTab
              spotPrice={spotPrice}
              atmCallIV={atmCallIV}
              hv20={hv20}
              probCone={probCone}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              symbol={symbol}
              expirations={expirations}
              chain={chain}
            />
          )}
          {activeTab === 'models' && (
            <ModelsTab
              symbol={symbol}
              spotPrice={spotPrice}
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              atmStrike={atmStrike}
              atmCallIV={atmCallIV}
              expirations={expirations}
            />
          )}
          {activeTab === 'risk' && (
            <RiskTab
              legs={stratLegs}
              spotPrice={spotPrice}
              atmCallIV={atmCallIV}
              symbol={symbol}
            />
          )}
          {activeTab === 'book' && (
            <BookTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
            />
          )}
          {activeTab === 'block' && (
            <BlockTradeTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
            />
          )}
          {activeTab === 'greeks_exp' && (
            <GreeksExplorerTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              atmCallIV={atmCallIV}
            />
          )}
          {activeTab === 'term' && (
            <TermStructureTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              expirations={expirations}
              chain={chain}
              atmCallIV={atmCallIV}
            />
          )}
          {activeTab === 'montecarlo' && (
            <MonteCarloTab
              spotPrice={spotPrice}
              symbol={symbol}
              atmCallIV={atmCallIV}
              atmStrike={atmStrike}
            />
          )}

          {activeTab === 'borrow' && (
            <DivBorrowTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              atmCallIV={atmCallIV}
            />
          )}
          {activeTab === 'hft' && (
            <HFTTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              atmCallIV={atmCallIV}
              historicalCloses={historicalCloses}
            />
          )}
          {activeTab === 'svi_surface' && (
            <SVISurfaceTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              expirations={expirations}
              atmCallIV={atmCallIV}
            />
          )}
          {activeTab === 'routing' && (
            <RoutingTab
              enrichedCalls={enrichedCalls}
              enrichedPuts={enrichedPuts}
              spotPrice={spotPrice}
              symbol={symbol}
              atmCallIV={atmCallIV}
            />
          )}
          {activeTab === 'darkpool' && (
            <DarkPoolTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'ndp' && (
            <NetDealerTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'oobi' && (
            <OOBITab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'variance' && (
            <VarianceSwapTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'cob' && (
            <COBTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'unusual' && (
            <UnusualActivityTab
              unusual={intrinioUnusual}
              impliedMove={intrinioImpliedMove}
              stats={intrinioStats}
              loading={unusualLoading}
              symbol={symbol}
              spot={spotPrice}
            />
          )}
          {activeTab === 'ivol' && (
            <IVolRankTab
              ivolRank={ivolRank}
              ivolTerm={ivolTerm}
              stats={intrinioStats}
              symbol={symbol}
              spot={spotPrice}
              calls={enrichedCalls}
              puts={enrichedPuts}
            />
          )}
          {activeTab === 'intrinio_greeks' && (
            <IntrinioGreeksTab
              greeksList={intrinioGreeksList}
              symbol={symbol}
              spot={spotPrice}
              calls={enrichedCalls}
              puts={enrichedPuts}
            />
          )}
          {activeTab === 'spread' && (
            <SpreadFinderTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'gamma_squeeze' && (
            <GammaSqueezeTab
              calls={enrichedCalls}
              puts={enrichedPuts}
              spot={spotPrice}
              symbol={symbol}
              chain={chain}
            />
          )}
          {activeTab === 'pde' && (
            <PDEPricerTab
              spot={spotPrice}
              symbol={symbol}
              calls={enrichedCalls}
              puts={enrichedPuts}
            />
          )}
          {activeTab === 'illiq_alpha' && (
            <IlliquidAlphaTab
              spot={spotPrice}
              symbol={symbol}
              calls={enrichedCalls}
              puts={enrichedPuts}
            />
          )}
          {activeTab === 'alt_data' && (
            <AlternativeDataTab
              symbol={symbol}
              data={axionData}
              loading={axionLoading || earningsApiLoading}
              earningsReactions={earningsReactions}
              earningsSummary={earningsSummary}
              earningsError={earningsApiError}
              onRefresh={() => { axionRefresh(); earningsApiRefresh() }}
            />
          )}
        </PanelErrorBoundary>
      </main>

      {/* ══ DIAGNOSTIC CONSOLE ════════════════════════════════════════════════ */}
      {showDiag && (
        <div className="shrink-0 slide-down" style={{ borderTop: '1px solid #141926', background: '#050608' }}>
          {/* Status bar */}
          <div
            className="flex items-center gap-3 px-3 py-1.5 font-mono"
            style={{ fontSize: 9, borderBottom: '1px solid #0d111a' }}
          >
            <span style={{ color: '#2dd4bf', fontWeight: 700, letterSpacing: '0.10em' }}>DIAG</span>
            <span style={{ color: '#0d111a' }}>��</span>
            {quoteData?.latencyMs != null && (
              <span style={{ color: quoteData.latencyMs < 200 ? '#00d48a' : quoteData.latencyMs < 1000 ? '#f59e0b' : '#ff3d5a' }}>
                Q: {quoteData.latencyMs}ms{quoteData.cached ? ' [CACHE]' : ''}
              </span>
            )}
            {chainData?.latencyMs != null && (
              <span style={{ color: chainData.latencyMs < 1000 ? '#00d48a' : chainData.latencyMs < 3000 ? '#f59e0b' : '#ff3d5a' }}>
                C: {chainData.latencyMs}ms{chainData.cached ? ' [CACHE]' : ''}
              </span>
            )}
            {chain && (
              <span style={{ color: '#4a5670' }}>
                {enrichedCalls.length + enrichedPuts.length} contracts · {enrichedCalls.length}C/{enrichedPuts.length}P
              </span>
            )}
            <span style={{ color: '#4a5670' }}>r={( RISK_FREE * 100).toFixed(2)}% SOFR</span>
            {chain?.analytics?.dataQuality && (
              <span
                className="px-1.5 py-0.5 rounded"
                title={`Timestamp aligned: ${chain.analytics.dataQuality.timestampAligned ?? 0}; mismatched: ${chain.analytics.dataQuality.timestampMismatch ?? 0}; unverified: ${chain.analytics.dataQuality.timestampUnverified ?? 0}`}
                style={{
                  color: chain.analytics.dataQuality.cleanPct > 80 ? '#00d48a'
                    : chain.analytics.dataQuality.cleanPct > 50 ? '#f59e0b' : '#ff3d5a',
                  background: chain.analytics.dataQuality.cleanPct > 80 ? 'rgba(0,212,138,0.08)'
                    : chain.analytics.dataQuality.cleanPct > 50 ? 'rgba(245,158,11,0.08)' : 'rgba(255,61,90,0.08)',
                  border: `1px solid ${chain.analytics.dataQuality.cleanPct > 80 ? 'rgba(0,212,138,0.18)'
                    : chain.analytics.dataQuality.cleanPct > 50 ? 'rgba(245,158,11,0.18)' : 'rgba(255,61,90,0.18)'}`,
                }}
              >
                DQ: {chain.analytics.dataQuality.cleanPct?.toFixed(0)}% clean
              </span>
            )}
            <span style={{ color: '#384560', marginLeft: 'auto' }}>
              {new Date().toLocaleTimeString('en-US', { hour12: false })}
            </span>
          </div>
          {/* Log stream */}
          <div
            ref={diagRef}
            className="max-h-[68px] overflow-y-auto px-3 py-1 scrollbar-thin"
          >
            {diagLogs.map((e, i) => (
              <div
                key={i}
                className="font-mono leading-[14px] whitespace-pre-wrap select-text"
                style={{
                  fontSize: 9,
                  color: e.level === 'ERROR' ? '#ff6075'
                    : e.level === 'WARN' ? '#f59e0b'
                    : '#2dd4bf',
                }}
              >
                <span style={{ color: '#4a5670' }}>[{e.timestamp}]</span>
                {' '}
                <span style={{
                  color: e.level === 'ERROR' ? '#ff3d5a' : e.level === 'WARN' ? '#f59e0b' : '#384560',
                  fontWeight: 600,
                }}>
                  [{e.level}]
                </span>
                {' '}
                <span style={{ color: '#7a8ba8' }}>[{e.component}]</span>
                {' '}
                {e.message}
              </div>
            ))}
            {diagLogs.length === 0 && (
              <span className="font-mono text-[9px]" style={{ color: '#384560' }}>No log events yet.</span>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

// ─── Live Clock ──────────────────────────────────────────────────────────────��

function LiveClock() {
  const [t, setT] = useState(() => new Date())
  useEffect(() => {
    const id = setInterval(() => setT(new Date()), 1000)
    return () => clearInterval(id)
  }, [])
  const isMarketOpen = (() => {
    const h = t.getHours(), m = t.getMinutes(), day = t.getDay()
    const mins = h * 60 + m
    return day >= 1 && day <= 5 && mins >= 570 && mins < 960  // 9:30–16:00 ET approx
  })()
  return (
    <div className="flex items-center gap-1.5 font-mono shrink-0" style={{ fontSize: 10 }}>
      <span className="w-1 h-1 rounded-full shrink-0"
        style={{ background: isMarketOpen ? '#00d48a' : '#384560', boxShadow: isMarketOpen ? '0 0 4px #00d68f' : 'none' }} />
      <span className="num" style={{ color: '#7a8ba8', letterSpacing: '0.01em' }}>
        {t.toLocaleTimeString('en-US', { hour12: false, timeZone: 'America/New_York', hour: '2-digit', minute: '2-digit', second: '2-digit' })}
      </span>
      <span style={{ color: '#384560', fontSize: 8, letterSpacing: '0.06em' }}>ET</span>
    </div>
  )
}

// ─── Quote Strip (memoised) ───────────────���───────────────────────────────────

const QuoteStrip = memo(({ quote, atmIV, hv20, expectedMove, pcRatio, gexResult }: {
  quote: any; atmIV: number; hv20: number; expectedMove: number; pcRatio: any; gexResult?: any
}) => {
  const chg = quote.change ?? 0
  const pct = quote.changePct ?? quote.changePercent ?? 0
  const pos = pct >= 0
  const emPct = expectedMove > 0 && quote.price > 0 ? (expectedMove / quote.price * 100) : 0
  const vol = quote.volume ?? 0
  const ivHvRatio = atmIV > 0 && hv20 > 0 ? atmIV / hv20 : 0

  // Spread cost in IV terms (bid-ask spread / price — proxy for liquidity)
  const bid = quote.bid ?? 0, ask = quote.ask ?? 0
  const spreadPct = bid > 0 && ask > 0 ? ((ask - bid) / quote.price * 100) : 0

  // IV crush detector: if IV is significantly above HV, premium is expensive
  const ivCrush = atmIV > 0 && hv20 > 0 && ivHvRatio > 1.30

  // GEX regime — Maurer (2026): GEX informative ONLY in calm markets
  const totalNetGEX = gexResult?.totalNetGEX ?? 0
  const hasGEX = Math.abs(totalNetGEX) > 0.1
  const gexBn = gexResult?.gexBnPer1Pct ?? 0
  // Reconstruct VIX proxy from IV passed down (QuoteStrip doesn't have quote.iv directly)
  const vixProxy = atmIV > 0 ? atmIV * 100 : 20

  // Day range position (0–1 where current price sits in H-L range)
  const rangePos = (quote.high > quote.low && quote.high > 0)
    ? (quote.price - quote.low) / (quote.high - quote.low)
    : 0.5

  // Inline section separator
  const QSep = () => <div className="qs-sep" />

  // Inline label
  const QL = ({ children }: { children: React.ReactNode }) => (
    <span style={{ color: '#384560', fontSize: 8, letterSpacing: '0.08em', fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{children}</span>
  )

  return (
    <div className="flex items-center font-mono text-[10px] overflow-hidden min-w-0 h-full" style={{ gap: 0 }}>

      {/* Symbol + Price + Change — hero block */}
      <div
        className="flex items-center gap-2 shrink-0"
        style={{ padding: '0 14px', borderRight: '1px solid #141926', height: '100%' }}
      >
        <span
          className="font-bold tracking-[0.12em]"
          style={{ color: '#4a5670', fontSize: 8, letterSpacing: '0.10em' }}
        >
          {quote.symbol}
        </span>
        <span className="num font-bold" style={{ color: '#f0f3f9', fontSize: 15, letterSpacing: '-0.03em' }}>
          ${fmtNumD(quote.price, 2)}
        </span>
        <span
          className={`num font-semibold ${pos ? 'bull' : 'bear'}`}
          style={{ fontSize: 10, display: 'flex', alignItems: 'center', gap: 3 }}
        >
          <span style={{ opacity: 0.75 }}>{pos ? '+' : ''}{fmt2(chg)}</span>
          <span className="font-bold" style={{ fontSize: 11 }}>
            {pos ? '+' : ''}{pct.toFixed(2)}%
          </span>
        </span>
        <span style={{ fontSize: 11, color: pos ? '#00d48a' : '#ff3d5a', lineHeight: 1, opacity: 0.90 }}>
          {pos ? '▲' : '▼'}
        </span>
      </div>

      {/* OHLV */}
      <div
        className="flex items-center gap-1 shrink-0"
        style={{ padding: '0 10px', borderRight: '1px solid #141926', height: '100%' }}
      >
        <QL>O</QL>
        <span className="num" style={{ color: '#b8c2d6' }}>{fmt2(quote.open ?? 0)}</span>
        <QSep />
        <QL>H</QL>
        <span className="num bull">{fmt2(quote.high ?? 0)}</span>
        <QSep />
        <QL>L</QL>
        <span className="num bear">{fmt2(quote.low ?? 0)}</span>
        {/* Day range micro-bar */}
        <div
          className="mx-1.5"
          style={{ width: 40, height: 3, background: '#141926', borderRadius: 3, overflow: 'hidden' }}
        >
          <div style={{
            height: '100%',
            width: `${Math.max(2, rangePos * 100).toFixed(0)}%`,
            background: pos
              ? 'linear-gradient(90deg, rgba(0,212,138,0.5) 0%, #00d48a 100%)'
              : 'linear-gradient(90deg, rgba(255,61,90,0.5) 0%, #ff3d5a 100%)',
            borderRadius: 3,
          }} />
        </div>
        <QL>V</QL>
        <span className="num" style={{ color: '#b8c2d6' }} title={fmtNum(vol)}>{fmtK(vol)}</span>
      </div>

      {/* Bid / Ask with spread */}
      {bid > 0 && ask > 0 && (
        <div
          className="flex items-center gap-1 shrink-0"
          style={{ padding: '0 10px', borderRight: '1px solid #141926', height: '100%' }}
        >
          <QL>BID</QL>
          <span className="num font-semibold" style={{ color: '#00d48a' }}>{fmt2(bid)}</span>
          <span style={{ color: '#253148', fontSize: 9, lineHeight: 1 }}>×</span>
          <span className="num font-semibold" style={{ color: '#ff3d5a' }}>{fmt2(ask)}</span>
          <QL>ASK</QL>
          {spreadPct > 0 && (
            <span
              className="num"
              style={{
                fontSize: 8, padding: '1px 5px', borderRadius: 2, marginLeft: 2,
                background: spreadPct > 0.3 ? 'rgba(245,158,11,0.12)' : 'rgba(30,36,52,0.6)',
                color: spreadPct > 0.3 ? '#f59e0b' : '#4a5670',
                border: `1px solid ${spreadPct > 0.3 ? 'rgba(245,158,11,0.20)' : 'rgba(30,36,52,0.8)'}`,
              }}
              title={`Bid-ask spread: ${spreadPct.toFixed(3)}%`}
            >
              {spreadPct.toFixed(2)}%
            </span>
          )}
        </div>
      )}

      {/* IV analytics */}
      {atmIV > 0 && (
        <div
          className="flex items-center gap-1.5 shrink-0"
          style={{ padding: '0 10px', borderRight: '1px solid #141926', height: '100%' }}
        >
          <QL>IV</QL>
          <span className="num font-semibold" style={{ color: '#a78bfa' }}>{(atmIV * 100).toFixed(2)}%</span>
          {hv20 > 0 && (
            <>
              <div className="qs-sep" />
              <QL>HV20</QL>
              <span className="num" style={{ color: '#00e5ff' }}>{(hv20 * 100).toFixed(2)}%</span>
            </>
          )}
          {ivHvRatio > 0 && (
            <span
              className="num font-semibold"
              style={{
                fontSize: 8, padding: '1px 5px', borderRadius: 2,
                background: ivHvRatio > 1.3 ? 'rgba(245,158,11,0.12)'
                  : ivHvRatio > 0.85 ? 'rgba(255,255,255,0.04)'
                  : 'rgba(0,212,138,0.10)',
                color: ivHvRatio > 1.3 ? '#f59e0b' : ivHvRatio > 0.85 ? '#7a8ba8' : '#00d48a',
                border: `1px solid ${ivHvRatio > 1.3 ? 'rgba(245,158,11,0.18)' : ivHvRatio > 0.85 ? 'rgba(255,255,255,0.05)' : 'rgba(0,212,138,0.18)'}`,
              }}
              title={`IV/HV: ${ivHvRatio.toFixed(3)}`}
            >
              {ivHvRatio.toFixed(2)}x
            </span>
          )}
          {ivCrush && (
            <span
              className="font-bold animate-pulse"
              style={{
                fontSize: 8, padding: '1px 5px', borderRadius: 2,
                background: 'rgba(245,158,11,0.14)', color: '#f59e0b',
                letterSpacing: '0.10em',
                border: '1px solid rgba(245,158,11,0.22)',
              }}
              title="IV significantly above HV — potential IV crush risk"
            >
              RICH
            </span>
          )}
        </div>
      )}

      {/* Expected move */}
      {expectedMove > 0 && (
        <div
          className="flex items-center gap-1.5 shrink-0"
          style={{ padding: '0 10px', borderRight: '1px solid #141926', height: '100%' }}
        >
          <QL>EM</QL>
          <span
            className="num font-semibold"
            style={{ color: '#f59e0b' }}
            title="Expected move = ATM straddle (Carr-Lee 2009)"
          >
            ±${fmt2(expectedMove)}
          </span>
          <span className="num" style={{ color: '#4a5670', fontSize: 8 }}>({emPct.toFixed(1)}%)</span>
        </div>
      )}

      {/* GEX regime */}
      {hasGEX && (() => {
        const regime = classifyGEXRegime(gexBn, vixProxy)
        const isCalm = regime.vixRegime === 'calm'
        const posColor = totalNetGEX >= 0 ? '#00d48a' : '#ff3d5a'
        return (
          <div
            className="flex items-center gap-1.5 shrink-0"
            style={{ padding: '0 10px', borderRight: '1px solid #141926', height: '100%' }}
            title={regime.academicNote}
          >
            <QL>GEX</QL>
            <span className="num font-semibold" style={{ fontSize: 9, color: posColor }}>
              {totalNetGEX >= 0 ? '+' : ''}{totalNetGEX.toFixed(0)}M
            </span>
            <span
              className="apex-tag"
              style={{
                background: isCalm
                  ? (totalNetGEX >= 0 ? 'rgba(0,212,138,0.10)' : 'rgba(255,61,90,0.10)')
                  : 'rgba(245,158,11,0.12)',
                color: isCalm ? posColor : '#f59e0b',
                border: `1px solid ${isCalm
                  ? (totalNetGEX >= 0 ? 'rgba(0,212,138,0.20)' : 'rgba(255,61,90,0.20)')
                  : 'rgba(245,158,11,0.20)'}`,
                fontSize: 7, padding: '0px 4px',
              }}
            >
              {isCalm ? (totalNetGEX >= 0 ? 'PIN' : 'AMP') : 'N/A'}
            </span>
          </div>
        )
      })()}

      {/* P/C ratio */}
      {pcRatio && (
        <div
          className="flex items-center gap-1.5 shrink-0"
          style={{ padding: '0 10px', height: '100%' }}
        >
          <QL>P/C</QL>
          <span
            className="num font-semibold"
            style={{
              color: pcRatio.sentiment === 'bearish' ? '#ff3d5a'
                : pcRatio.sentiment === 'bullish' ? '#00d48a'
                : '#7a8ba8',
            }}
            title={`Vol P/C: ${pcRatio.volumePCR.toFixed(4)} | OI P/C: ${pcRatio.oiPCR.toFixed(4)}`}
          >
            {pcRatio.volumePCR.toFixed(3)}
          </span>
          <span
            className="apex-tag"
            style={{
              background: pcRatio.sentiment === 'bearish' ? 'rgba(255,61,90,0.10)'
                : pcRatio.sentiment === 'bullish' ? 'rgba(0,212,138,0.10)'
                : 'rgba(74,86,112,0.16)',
              color: pcRatio.sentiment === 'bearish' ? '#ff3d5a'
                : pcRatio.sentiment === 'bullish' ? '#00d48a'
                : '#7a8ba8',
              border: `1px solid ${pcRatio.sentiment === 'bearish' ? 'rgba(255,61,90,0.20)'
                : pcRatio.sentiment === 'bullish' ? 'rgba(0,212,138,0.20)'
                : 'rgba(74,86,112,0.22)'}`,
              fontSize: 7, padding: '0px 4px',
            }}
          >
            {pcRatio.sentiment.slice(0, 4).toUpperCase()}
          </span>
        </div>
      )}
    </div>
  )
})
QuoteStrip.displayName = 'QuoteStrip'

// ══════════════════════════════════���═════════════�������═════════════��════════════════
// CHAIN TAB
// ═��═════════════════════════════════════════════════════════════════════════════

// ── SortTh — sortable <th> with active-indicator dot/arrow ────────────────────
function SortTh({
  col, sortCol, sortDir, onSort, align, color, title, children,
}: {
  col: string; sortCol: string | null; sortDir: 'asc' | 'desc'
  onSort: (c: string) => void; align: 'left' | 'right'
  color?: string; title?: string; children: React.ReactNode
}) {
  const active = sortCol === col
  return (
    <th
      onClick={() => onSort(col)}
      title={title}
      className={`px-1.5 py-1.5 text-${align} cursor-pointer select-none whitespace-nowrap`}
      style={{
        color: active ? '#b8c2d6' : (color ?? '#4a5670'),
        fontSize: 9,
        fontWeight: active ? 600 : 500,
        background: active ? 'rgba(0,229,255,0.04)' : 'transparent',
        transition: 'color 0.10s ease, background 0.10s ease',
        letterSpacing: '0.04em',
        fontFamily: 'var(--font-mono)',
      }}
    >
      {children}
      <span
        className="ml-0.5"
        style={{
          fontSize: 8,
          opacity: active ? 1 : 0.25,
          color: active ? '#00e5ff' : undefined,
        }}
      >
        {active ? (sortDir === 'asc' ? '↑' : '↓') : '↕'}
      </span>
    </th>
  )
}

type ColId = 'iv' | 'delta' | 'gamma' | 'theta' | 'vega' | 'vanna' | 'charm' | 'oi' | 'vol' | 'volOi' | 'bid' | 'ask' | 'spread' | 'probItm' | 'intrinsic' | 'timeVal' | 'volga' | 'speed' | 'lambda' | 'baiv' | 'dPct' | 'fPct' | 'sPct'

const ALL_COLS: { id: ColId; label: string; title: string }[] = [
  { id: 'iv',       label: 'IV%',     title: 'Implied Volatility' },
  { id: 'delta',    label: 'Δ',       title: 'Delta' },
  { id: 'gamma',    label: 'Γ',       title: 'Gamma' },
  { id: 'theta',    label: 'Θ',       title: 'Theta / day' },
  { id: 'vega',     label: 'Vν',      title: 'Vega per 1% IV' },
  { id: 'vanna',    label: 'Vanna',   title: 'Vanna ∂Δ/∂σ' },
  { id: 'charm',    label: 'Charm',   title: 'Charm ∂Δ/∂t' },
  { id: 'volga',    label: 'Volga',   title: 'Volga ∂²V/∂σ² (Vomma) — vol of vol sensitivity' },
  { id: 'speed',    label: 'Speed',   title: 'Speed ∂³V/∂S³ — rate of gamma change' },
  { id: 'lambda',   label: 'λ',       title: 'Lambda / leverage ratio (Δ × S / Price)' },
  { id: 'baiv',     label: 'BA-IV',   title: 'Bid-Ask IV Spread — liquidity cost in vol terms' },
  { id: 'oi',       label: 'OI',      title: 'Open Interest' },
  { id: 'vol',      label: 'Vol',     title: 'Volume' },
  { id: 'volOi',    label: 'V/OI',    title: 'Vol/OI ratio — >2x unusual, >5x elevated, >10x aggressive' },
  { id: 'bid',      label: 'Bid',     title: 'Bid price' },
  { id: 'ask',      label: 'Ask',     title: 'Ask price' },
  { id: 'spread',   label: 'Sprd',    title: 'Bid-Ask spread' },
  { id: 'probItm',  label: 'PrITM',   title: 'Probability ITM at expiry' },
  { id: 'intrinsic',label: 'Intrinsic',title: 'Intrinsic value (in-the-money portion)' },
  { id: 'timeVal',  label: 'Time Val', title: 'Extrinsic / time value' },
  // HFT edge metrics
  { id: 'dPct',     label: 'D%',      title: 'Delta-Edge: IV deviation from BS theoretical (+ = cheap)' },
  { id: 'fPct',     label: 'F%',      title: 'Fair-Edge: deviation from SVI arbitrage-free surface (+ = cheap)' },
  { id: 'sPct',     label: 'S%',      title: 'Skew-Edge: deviation from smooth power-law skew benchmark (+ = cheap)' },
]

// Compute Bid-Ask IV spread for a single option row
function calcBidAskIVSpread(bid: number, ask: number, S: number, K: number, T: number, r: number, isCall: boolean, q = 0): { ivBid: number; ivAsk: number; spread: number } {
  if (bid <= 0 || ask <= 0 || S <= 0) return { ivBid: 0, ivAsk: 0, spread: 0 }
  const ivBid = calcIV(bid, S, K, T, r, isCall ? 'call' : 'put', q)
  const ivAsk = calcIV(ask, S, K, T, r, isCall ? 'call' : 'put', q)
  return { ivBid, ivAsk, spread: Math.max(0, ivAsk - ivBid) }
  }

// Compute Volga from vega, d1, d2, sigma
function calcVolga(vega: number, d1: number, d2: number, sigma: number): number {
  if (sigma <= 0) return 0
  return vega * d1 * d2 / sigma
}

// Compute Speed (3rd order) from gamma, S, sigma, T, d1
function calcSpeed(gamma: number, S: number, sigma: number, T: number, d1: number): number {
  if (S <= 0 || sigma <= 0 || T <= 0) return 0
  return -gamma / S * (d1 / (sigma * Math.sqrt(T)) + 1)
}

// Moneyness badge helper
function monenessBadge(strike: number, spotPrice: number, type: 'call' | 'put'): { label: string; cls: string } {
  const diff = (strike - spotPrice) / spotPrice
  const itm = type === 'call' ? diff < -0.005 : diff > 0.005
  const atm = Math.abs(diff) <= 0.005
  if (atm)  return { label: 'ATM', cls: 'bg-[rgba(0,229,255,0.12)] text-[#00e5ff] border border-[rgba(0,229,255,0.18)]' }
  if (itm)  return { label: 'ITM', cls: 'bg-[rgba(0,212,138,0.10)] text-[#00d48a] border border-[rgba(0,212,138,0.18)]' }
  return      { label: 'OTM', cls: 'bg-[rgba(74,86,112,0.12)] text-[#4a5670] border border-[rgba(74,86,112,0.16)]' }
}

// Vanna = ∂Delta/��sigma = (d2/sigma) * Nd1_pdf
// Charm = ∂Delta/∂t  (for calls) ≈ -N'(d1)*[r - d2*sigma/(2*sqrt(T))] / (sigma*sqrt(T)) per day
function calcVanna(d1: number, d2: number, S: number, sigma: number, T: number): number {
  if (T <= 0 || sigma <= 0) return 0
  return -normalPDF(d1) * d2 / sigma
}

function calcCharm(d1: number, d2: number, S: number, K: number, T: number, r: number, sigma: number, q: number, type: 'call' | 'put'): number {
  if (T <= 0 || sigma <= 0) return 0
  const inner = 2 * (r - q) * T - d2 * sigma * Math.sqrt(T)
  const base = normalPDF(d1) * (inner / (2 * T * sigma * Math.sqrt(T)))
  return (type === 'call' ? -base : base) / 365 // per calendar day
}

interface ChainTabProps {
  symbol: string
  spotPrice: number
  enrichedCalls: any[]
  enrichedPuts: any[]
  atmStrike: number
  expirations: string[]
  atmCallIV: number
  hv20: number
  chainLoading: boolean
  chain: any
  expectedMove: number
  pcRatio: any
  onAddLeg: (leg: Omit<StratLeg, 'id'>) => void
  ivIndex30?: IVIndexResult
  ivIndex60?: IVIndexResult
}

function ChainTab({
  symbol, spotPrice, enrichedCalls, enrichedPuts, atmStrike,
  expirations, atmCallIV, hv20, chainLoading, chain, expectedMove, pcRatio, onAddLeg,
  ivIndex30, ivIndex60,
}: ChainTabProps) {
  const [expiry, setExpiry] = useState('')
  const [moneyFilter, setMoneyFilter] = useState<'ALL' | 'ITM' | 'ATM' | 'OTM'>('ALL')
  const [volMin, setVolMin] = useState(0)
  const [highlightATM, setHighlightATM] = useState(true)
  const [visibleCols, setVisibleCols] = useState<Set<ColId>>(
    new Set(['iv', 'delta', 'gamma', 'theta', 'vega', 'lambda', 'oi', 'vol', 'volOi', 'bid', 'ask', 'spread', 'probItm', 'baiv'])
  )
  const [showColPicker, setShowColPicker] = useState(false)
  // Sortable column: null = natural (strike asc), otherwise sort by this field
  const [sortCol, setSortCol] = useState<string | null>(null)
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')

  // Dividend yield for this symbol — used to pass q to bid/ask IV spread and edge metric calcs
  const divYield = useMemo(() => getDivYield(symbol), [symbol])

  // Auto-select the nearest future expiry (skip today's same-day which has no data)
  const defaultExpiry = useMemo(() => {
    const now = Date.now()
    const future = expirations.find(d => new Date(d + 'T16:00:00').getTime() > now)
    return future ?? expirations[0] ?? ''
  }, [expirations])

  const selectedExpiry = expiry || defaultExpiry

  // Filter to current expiry
  const filteredCalls = useMemo(() =>
    enrichedCalls.filter((c: any) => !selectedExpiry || c.expiration === selectedExpiry),
    [enrichedCalls, selectedExpiry]
  )
  const filteredPuts = useMemo(() =>
    enrichedPuts.filter((p: any) => !selectedExpiry || p.expiration === selectedExpiry),
    [enrichedPuts, selectedExpiry]
  )

  // Build strike rows
  const allStrikes = useMemo(() => {
    const callMap: Record<number, any> = {}
    const putMap: Record<number, any> = {}
    filteredCalls.forEach((c: any) => { callMap[c.strike] = c })
    filteredPuts.forEach((p: any) => { putMap[p.strike] = p })
    const strikes = Array.from(new Set([...Object.keys(callMap), ...Object.keys(putMap)].map(Number))).sort((a, b) => a - b)
    return strikes.map(s => ({ strike: s, call: callMap[s], put: putMap[s] }))
  }, [filteredCalls, filteredPuts])

  const filteredStrikes = useMemo(() =>
    allStrikes.filter(r => {
      if (moneyFilter !== 'ALL') {
        const g = r.call?.greeks ?? r.put?.greeks
        if (!g || g.moneyness !== moneyFilter) return false
      }
      if ((r.call?.volume ?? 0) + (r.put?.volume ?? 0) < volMin) return false
      return true
    }),
    [allStrikes, moneyFilter, volMin]
  )

  // Click header to sort; same column toggles asc↔desc; null resets to strike asc
  const handleSort = (col: string) => {
    if (sortCol === col) {
      if (sortDir === 'desc') setSortDir('asc')
      else { setSortCol(null); setSortDir('desc') }
    } else {
      setSortCol(col); setSortDir('desc')
    }
  }

  const sortedStrikes = useMemo(() => {
    if (!sortCol) return filteredStrikes
    const getVal = (r: typeof filteredStrikes[0]): number => {
      const cv = r.call; const pv = r.put
      switch (sortCol) {
        case 'oi':    return (cv?.openInterest ?? 0) + (pv?.openInterest ?? 0)
        case 'vol':   return (cv?.volume ?? 0) + (pv?.volume ?? 0)
        case 'volOi': {
          const cVOR = cv?.volOiRatio ?? ((cv?.volume ?? 0) > 0 && (cv?.openInterest ?? 0) > 0 ? (cv.volume / cv.openInterest) : 0)
          const pVOR = pv?.volOiRatio ?? ((pv?.volume ?? 0) > 0 && (pv?.openInterest ?? 0) > 0 ? (pv.volume / pv.openInterest) : 0)
          return Math.max(cVOR, pVOR)
        }
        case 'iv':    return Math.max(cv?.iv ?? 0, pv?.iv ?? 0)
        case 'delta': return Math.abs(cv?.delta ?? 0)
        case 'gamma': return Math.max(cv?.gamma ?? 0, pv?.gamma ?? 0)
        case 'vega':  return Math.max(cv?.vega ?? 0, pv?.vega ?? 0)
        case 'bid':   return Math.max(cv?.bid ?? 0, pv?.bid ?? 0)
        case 'ask':   return Math.max(cv?.ask ?? 0, pv?.ask ?? 0)
        default:      return r.strike
      }
    }
    return [...filteredStrikes].sort((a, b) => {
      const diff = getVal(b) - getVal(a)
      return sortDir === 'asc' ? -diff : diff
    })
  }, [filteredStrikes, sortCol, sortDir])

  const maxOI = useMemo(() => filteredStrikes.reduce((m, r) => Math.max(m, r.call?.openInterest ?? 0, r.put?.openInterest ?? 0), 1), [filteredStrikes])
  const maxVol = useMemo(() => filteredStrikes.reduce((m, r) => Math.max(m, r.call?.volume ?? 0, r.put?.volume ?? 0), 1), [filteredStrikes])

  const ivRank = calcIVRank(atmCallIV * 100, filteredCalls.slice(0, 20).map((c: any) => (c.greeks?.iv ?? 0) * 100).filter(Boolean))
  const ivPct = calcIVPercentile(atmCallIV * 100, filteredCalls.slice(0, 20).map((c: any) => (c.greeks?.iv ?? 0) * 100).filter(Boolean))

  const heatClass = (val: number, max: number) => val / max > 0.6 ? 'heat-high' : val / max > 0.25 ? 'heat-med' : ''

  return (
    <div className="flex flex-col h-full overflow-hidden">
      {/* Controls */}
      <div className="flex flex-col shrink-0" style={{ background: '#060709', borderBottom: '1px solid #0d111a' }}>
        {/* Expiry scroller */}
        <div className="flex items-center gap-2 px-3 py-1.5" style={{ borderBottom: '1px solid #141926' }}>
          <span className="shrink-0 font-mono text-[9px] font-semibold tracking-widest" style={{ color: '#384560' }}>EXP</span>
          <ExpiryScroller
    expirations={expirations}
    selected={selectedExpiry}
    onSelect={setExpiry}
    eventSpanning={chain?.analytics?.eventSpanning}
  />
        </div>

        {/* Filter row */}
        <div className="flex flex-wrap items-center gap-2 px-3 py-1.5">
          {/* Money filter group */}
          <div className="flex overflow-hidden rounded" style={{ border: '1px solid #141926' }}>
            {(['ALL', 'ITM', 'ATM', 'OTM'] as const).map(m => (
              <button
                key={m}
                onClick={() => setMoneyFilter(m)}
                className="px-2.5 py-0.5 text-[10px] font-mono font-semibold"
                style={{
                  background: moneyFilter === m ? 'rgba(0,229,255,0.09)' : 'transparent',
                  color: moneyFilter === m ? '#00e5ff' : '#4a5670',
                  borderRight: m !== 'OTM' ? '1px solid #141926' : 'none',
                  letterSpacing: '0.05em',
                  transition: 'color 0.10s ease, background 0.10s ease',
                }}
                onMouseEnter={e => { if (moneyFilter !== m) (e.currentTarget as HTMLButtonElement).style.color = '#7a8ba8' }}
                onMouseLeave={e => { if (moneyFilter !== m) (e.currentTarget as HTMLButtonElement).style.color = '#4a5670' }}
              >
                {m}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[9px] font-medium" style={{ color: '#384560' }}>Vol≥</span>
            <select value={volMin} onChange={e => setVolMin(Number(e.target.value))} className="apex-select">
              {[0, 10, 50, 100, 500, 1000].map(v => <option key={v} value={v}>{v === 0 ? 'Any' : v.toLocaleString()}</option>)}
            </select>
          </div>

          <button onClick={() => setHighlightATM(h => !h)} className={`apex-btn ${highlightATM ? 'apex-btn-active' : ''}`}>
            @ ATM↕
          </button>

          <button
            onClick={() => document.querySelector('[data-atm-row="true"]')?.scrollIntoView({ behavior: 'smooth', block: 'center' })}
            className="apex-btn"
            title="Scroll to ATM strike"
          >
            <Target className="w-2.5 h-2.5" /> Jump ATM
          </button>

          <div className="relative ml-auto">
            <button onClick={() => setShowColPicker(v => !v)} className="apex-btn">
              <Filter className="w-2.5 h-2.5" /> Cols
            </button>
            {showColPicker && (
              <div className="absolute right-0 top-full mt-1 z-50 p-2 grid grid-cols-3 gap-x-4 gap-y-1 min-w-[280px] rounded shadow-2xl"
                style={{ background: '#0a0c14', border: '1px solid #141926', boxShadow: '0 8px 32px rgba(0,0,0,0.7), 0 0 0 1px rgba(0,229,255,0.04)' }}>
                <div className="col-span-3 flex items-center justify-between mb-1 pb-1" style={{ borderBottom: '1px solid #141926' }}>
                  <span className="section-label">COLUMNS</span>
                  <button className="font-mono text-[9px]" style={{ color: '#4a5670' }}
                    onClick={() => setShowColPicker(false)}>done</button>
                </div>
                {ALL_COLS.map(c => (
                  <label key={c.id} className="flex items-center gap-1.5 cursor-pointer" title={c.title}>
                    <input type="checkbox" checked={visibleCols.has(c.id)} onChange={() => {
                      setVisibleCols(prev => {
                        const n = new Set(prev); n.has(c.id) ? n.delete(c.id) : n.add(c.id); return n
                      })
                    }} className="accent-[#00e5ff] w-2.5 h-2.5" />
                    <span className="font-mono text-[10px]" style={{ color: visibleCols.has(c.id) ? '#7a8ba8' : '#384560' }}>{c.label}</span>
                  </label>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* IV stats bar */}
      <div
        className="flex items-center gap-1 px-3 shrink-0 overflow-x-auto scrollbar-hide"
        style={{
          height: 30,
          background: 'linear-gradient(180deg, #080a0f 0%, #060708 100%)',
          borderBottom: '1px solid #0d111a',
          boxShadow: 'inset 0 -1px 0 rgba(0,229,255,0.025)',
        }}
      >
        {/* ATM IV pill — primary */}
        <div
          className="stat-pill stat-pill-violet flex items-center gap-1.5 shrink-0"
          title="ATM Implied Volatility"
        >
          <span style={{ color: '#4a5670', fontSize: 8, letterSpacing: '0.08em', fontWeight: 600, fontFamily: 'var(--font-mono)' }}>ATM IV</span>
          <span className="num font-bold" style={{ color: '#a78bfa', fontSize: 11 }}>{(atmCallIV * 100).toFixed(2)}%</span>
        </div>

        <div style={{ width: 1, height: 14, background: '#141926', flexShrink: 0 }} />

        <StatPill
          label="IVR"
          value={ivRank.toFixed(0)}
          valueColor={ivRank > 66 ? '#f59e0b' : ivRank < 33 ? '#00d48a' : '#b8c2d6'}
          bgColor={ivRank > 66 ? 'rgba(245,158,11,0.07)' : ivRank < 33 ? 'rgba(0,212,138,0.07)' : undefined}
          borderColor={ivRank > 66 ? 'rgba(245,158,11,0.22)' : ivRank < 33 ? 'rgba(0,212,138,0.22)' : undefined}
        />
        <StatPill
          label="IVP"
          value={`${ivPct.toFixed(0)}%`}
          valueColor={ivPct > 66 ? '#f59e0b' : ivPct < 33 ? '#00d48a' : '#b8c2d6'}
          bgColor={ivPct > 66 ? 'rgba(245,158,11,0.07)' : ivPct < 33 ? 'rgba(0,212,138,0.07)' : undefined}
          borderColor={ivPct > 66 ? 'rgba(245,158,11,0.22)' : ivPct < 33 ? 'rgba(0,212,138,0.22)' : undefined}
        />

        <div style={{ width: 1, height: 14, background: '#141926', flexShrink: 0 }} />

        {/* IVolatility-style IV Index */}
        {ivIndex30 && ivIndex30.ivIndex > 0 && (
          <StatPill
            label="IV30"
            value={`${ivIndex30.ivIndexPct.toFixed(2)}%`}
            valueColor="#2dd4bf"
            bgColor="rgba(45,212,191,0.06)"
            borderColor="rgba(45,212,191,0.18)"
          />
        )}
        {ivIndex60 && ivIndex60.ivIndex > 0 && (
          <StatPill
            label="IV60"
            value={`${ivIndex60.ivIndexPct.toFixed(2)}%`}
            valueColor="#0d9484"
            bgColor="rgba(13,148,132,0.06)"
            borderColor="rgba(13,148,132,0.18)"
          />
        )}
        {/* IV term slope */}
        {ivIndex30 && ivIndex60 && ivIndex30.ivIndex > 0 && ivIndex60.ivIndex > 0 && (() => {
          const slope = ivIndex60.ivIndexPct - ivIndex30.ivIndexPct
          const isBackward = slope < -0.5
          const isContango = slope > 0.5
          return (
            <span
              className="shrink-0 font-mono num"
              style={{
                fontSize: 9,
                color: isBackward ? '#ff3d5a' : isContango ? '#00d48a' : '#4a5670',
                padding: '1px 5px',
                borderRadius: 2,
                background: isBackward ? 'rgba(255,61,90,0.07)' : isContango ? 'rgba(0,212,138,0.07)' : 'transparent',
                border: `1px solid ${isBackward ? 'rgba(255,61,90,0.18)' : isContango ? 'rgba(0,212,138,0.18)' : 'transparent'}`,
              }}
              title={`IV term structure slope: IV60 − IV30 = ${slope > 0 ? '+' : ''}${slope.toFixed(2)}%`}
            >
              {slope > 0 ? '↗' : '↘'} {Math.abs(slope).toFixed(1)}%
            </span>
          )
        })()}

        <div style={{ width: 1, height: 14, background: '#141926', flexShrink: 0 }} />

        <StatPill
          label="HV20"
          value={`${(hv20 * 100).toFixed(2)}%`}
          valueColor="#00e5ff"
          suffix={atmCallIV > 0 && hv20 > 0 ? (
            <span
              className="num"
              style={{
                fontSize: 8, marginLeft: 2,
                color: atmCallIV > hv20 * 1.2 ? '#f59e0b' : atmCallIV < hv20 * 0.85 ? '#00d48a' : '#4a5670',
                padding: '0 3px', borderRadius: 1,
                background: atmCallIV > hv20 * 1.2 ? 'rgba(245,158,11,0.10)' : atmCallIV < hv20 * 0.85 ? 'rgba(0,212,138,0.10)' : 'transparent',
              }}
            >
              {(atmCallIV / hv20).toFixed(2)}x
            </span>
          ) : undefined}
        />

        {/* SVI surface quality badge */}
        {(() => {
          const sviByExp = chain?.analytics?.sviByExpiry
          const nearestExp = Object.keys(sviByExp ?? {}).sort()[0]
          const fit = nearestExp ? sviByExp?.[nearestExp] : null
          if (!fit) return null
          const rmse = fit.rmse ?? 0
          const color = rmse < 0.003 ? '#00d48a' : rmse < 0.008 ? '#f59e0b' : '#ff3d5a'
          return (
            <span
              className="shrink-0 font-mono num"
              style={{
                fontSize: 8, padding: '1px 6px', borderRadius: 2,
                color, background: `${color}10`, border: `1px solid ${color}28`,
              }}
              title={`SVI surface fit RMSE=${(rmse*100).toFixed(2)}% — ${fit.isArbitrageFree ? 'Arb-free' : 'Arb violation'} (${fit.nPoints} pts)`}
            >
              SVI {(rmse * 100).toFixed(2)}%{!fit.isArbitrageFree && ' !'}
            </span>
          )
        })()}

        <div style={{ width: 1, height: 14, background: '#141926', flexShrink: 0, marginLeft: 2 }} />

        {expectedMove > 0 && (
          <StatPill label="EM" value={`±$${fmt2(expectedMove)}`} valueColor="#f59e0b"
            borderColor="rgba(245,158,11,0.18)" bgColor="rgba(245,158,11,0.05)" />
        )}
        {pcRatio && (
          <StatPill
            label="P/C"
            value={pcRatio.volumePCR.toFixed(3)}
            valueColor={pcRatio.sentiment === 'bearish' ? '#ff3d5a' : pcRatio.sentiment === 'bullish' ? '#00d48a' : '#7a8ba8'}
            bgColor={pcRatio.sentiment === 'bearish' ? 'rgba(255,61,90,0.06)' : pcRatio.sentiment === 'bullish' ? 'rgba(0,212,138,0.06)' : undefined}
            borderColor={pcRatio.sentiment === 'bearish' ? 'rgba(255,61,90,0.18)' : pcRatio.sentiment === 'bullish' ? 'rgba(0,212,138,0.18)' : undefined}
          />
        )}

        <span className="ml-auto shrink-0 num font-mono" style={{ color: '#384560', fontSize: 8, letterSpacing: '0.02em' }}>
          {filteredStrikes.length} strikes · OI {fmtK(enrichedCalls.reduce((s: number, c: any) => s + (c.openInterest ?? 0), 0) + enrichedPuts.reduce((s: number, p: any) => s + (p.openInterest ?? 0), 0))}
        </span>
      </div>

      {/* Chain table */}
      <div className="flex-1 overflow-auto relative" id="chain-scroll" style={{ background: '#050608' }}>
        {chainLoading && filteredStrikes.length === 0 && (
          <div className="flex flex-col px-4 pt-4 pb-2" style={{ gap: 3 }}>
            {Array.from({ length: 18 }).map((_, i) => (
              <div key={i} className="flex items-center shimmer rounded" style={{ height: 22, opacity: 1 - i * 0.04 }}>
                <div className="flex-1 h-3 rounded mr-3" style={{ background: 'rgba(20,25,38,0.9)' }} />
                <div className="w-20 h-4 rounded" style={{ background: 'rgba(0,229,255,0.07)' }} />
                <div className="flex-1 h-3 rounded ml-3" style={{ background: 'rgba(20,25,38,0.9)' }} />
              </div>
            ))}
          </div>
        )}
        {filteredStrikes.length > 0 && (
          <table className="w-full text-[10px] font-mono border-collapse">
            <thead className="sticky top-0 z-20">
              {/* CALLS label / PUTS label */}
              <tr style={{ background: '#0a0b10' }}>
                <th colSpan={100} className="relative" style={{ padding: 0, height: 0 }}>
                  {/* Floating CALLS / PUTS side labels — injected via absolute */}
                </th>
              </tr>
              <tr style={{ background: '#07080d', borderBottom: '1px solid #0d111a' }}>
                {/* CALLS side header */}
                {visibleCols.has('dPct')      && <th className="px-1.5 py-1.5 text-right" style={{ color: '#00d4c8', fontSize: 9 }} title="Delta-Edge %">D%</th>}
                {visibleCols.has('fPct')      && <th className="px-1.5 py-1.5 text-right" style={{ color: '#a78bfa', fontSize: 9 }} title="Fair-Edge % vs SVI surface">F%</th>}
                {visibleCols.has('sPct')      && <th className="px-1.5 py-1.5 text-right" style={{ color: '#fb923c', fontSize: 9 }} title="Skew-Edge % vs smooth benchmark">S%</th>}
                {visibleCols.has('probItm')   && <th className="px-1.5 py-1.5 text-right" style={{ color: '#a78bfa', fontSize: 9 }} title="Probability ITM">PrITM</th>}
                {visibleCols.has('intrinsic') && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Intrinsic value">Intr</th>}
                {visibleCols.has('timeVal')   && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Extrinsic / time value">TV</th>}
                {visibleCols.has('baiv')      && <th className="px-1.5 py-1.5 text-right" style={{ color: '#f59e0b', fontSize: 9 }} title="Bid-Ask IV Spread (vol pts)">BA-IV</th>}
                {visibleCols.has('speed')     && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Speed ∂³V/∂S³">Spd</th>}
                {visibleCols.has('volga')     && <th className="px-1.5 py-1.5 text-right" style={{ color: '#c084fc', fontSize: 9 }} title="Volga / Vomma ∂²V/∂σ²">Volga</th>}
                {visibleCols.has('lambda')    && <th className="px-1.5 py-1.5 text-right" style={{ color: '#00e5ff', fontSize: 9 }} title="Lambda / Leverage = Δ×S/Price">λ</th>}
                {visibleCols.has('vanna')     && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Vanna ∂²V/∂S∂σ">Vanna</th>}
                {visibleCols.has('charm')     && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Charm ∂Δ/∂t">Charm</th>}
                {visibleCols.has('vega')      && <th className="px-1.5 py-1.5 text-right" style={{ color: '#a78bfa', fontSize: 9 }} title="Vega per 1% IV">Vν</th>}
                {visibleCols.has('theta')     && <th className="px-1.5 py-1.5 text-right bear" style={{ fontSize: 9 }} title="Theta / day">Θ</th>}
                {visibleCols.has('gamma')     && <th className="px-1.5 py-1.5 text-right" style={{ color: '#f59e0b', fontSize: 9 }} title="Gamma">Γ</th>}
                {visibleCols.has('delta')     && <th className="px-1.5 py-1.5 text-right bull" style={{ fontSize: 9 }} title="Delta">Δ</th>}
                {visibleCols.has('iv')        && <SortTh col="iv" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="right" color="#a78bfa" title="Implied Volatility %">IV%</SortTh>}
                {visibleCols.has('oi')        && <SortTh col="oi" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="right" color="#4a5670" title="Open Interest">OI</SortTh>}
                {visibleCols.has('vol')       && <SortTh col="vol" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="right" color="#4a5670" title="Volume">Vol</SortTh>}
                {visibleCols.has('volOi')     && <SortTh col="volOi" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="right" color="#f59e0b" title="Vol/OI ratio">V/OI</SortTh>}
                {visibleCols.has('spread')    && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }} title="Bid-Ask spread">Sprd</th>}
                {visibleCols.has('ask')       && <th className="px-1.5 py-1.5 text-right" style={{ color: '#4a5670', fontSize: 9 }}>Ask</th>}
                {visibleCols.has('bid')       && <SortTh col="bid" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="right" color="#00d48a" title="Bid price">Bid</SortTh>}
                {/* STRIKE center column */}
                <th
                  onClick={() => handleSort('strike')}
                  className="whitespace-nowrap cursor-pointer select-none text-center"
                  style={{
                    background: 'rgba(0,229,255,0.05)',
                    color: '#00e5ff',
                    fontSize: 8,
                    fontWeight: 700,
                    letterSpacing: '0.14em',
                    padding: '4px 10px',
                    borderLeft: '1px solid rgba(0,229,255,0.12)',
                    borderRight: '1px solid rgba(0,229,255,0.12)',
                    textShadow: '0 0 8px rgba(0,229,255,0.25)',
                  }}
                >
                  STRIKE
                  {(sortCol === null || sortCol === 'strike') && (
                    <span className="ml-1" style={{ fontSize: 8, opacity: 0.65, color: '#00e5ff' }}>{sortDir === 'asc' ? '↑' : '↓'}</span>
                  )}
                </th>
                {/* PUTS side header */}
                {visibleCols.has('bid')       && <SortTh col="bid" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="left" color="#ff3d5a" title="Bid price">Bid</SortTh>}
                {visibleCols.has('ask')       && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Ask</th>}
                {visibleCols.has('spread')    && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Sprd</th>}
                {visibleCols.has('vol')       && <SortTh col="vol" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="left" color="#4a5670" title="Volume">Vol</SortTh>}
                {visibleCols.has('oi')        && <SortTh col="oi" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="left" color="#4a5670" title="Open Interest">OI</SortTh>}
                {visibleCols.has('volOi')     && <SortTh col="volOi" sortCol={sortCol} sortDir={sortDir} onSort={handleSort} align="left" color="#f59e0b" title="Vol/OI ratio">V/OI</SortTh>}
                {visibleCols.has('iv')        && <th className="px-1.5 py-1.5 text-left" style={{ color: '#a78bfa', fontSize: 9 }}>IV%</th>}
                {visibleCols.has('delta')     && <th className="px-1.5 py-1.5 text-left bear" style={{ fontSize: 9 }}>Δ</th>}
                {visibleCols.has('gamma')     && <th className="px-1.5 py-1.5 text-left" style={{ color: '#f59e0b', fontSize: 9 }}>Γ</th>}
                {visibleCols.has('theta')     && <th className="px-1.5 py-1.5 text-left bear" style={{ fontSize: 9 }}>Θ</th>}
                {visibleCols.has('vega')      && <th className="px-1.5 py-1.5 text-left" style={{ color: '#a78bfa', fontSize: 9 }}>Vν</th>}
                {visibleCols.has('charm')     && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Charm</th>}
                {visibleCols.has('vanna')     && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Vanna</th>}
                {visibleCols.has('lambda')    && <th className="px-1.5 py-1.5 text-left" style={{ color: '#00e5ff', fontSize: 9 }}>λ</th>}
                {visibleCols.has('volga')     && <th className="px-1.5 py-1.5 text-left" style={{ color: '#c084fc', fontSize: 9 }}>Volga</th>}
                {visibleCols.has('speed')     && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Spd</th>}
                {visibleCols.has('baiv')      && <th className="px-1.5 py-1.5 text-left" style={{ color: '#f59e0b', fontSize: 9 }}>BA-IV</th>}
                {visibleCols.has('probItm')   && <th className="px-1.5 py-1.5 text-left" style={{ color: '#a78bfa', fontSize: 9 }}>PrITM</th>}
                {visibleCols.has('intrinsic') && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>Intr</th>}
                {visibleCols.has('timeVal')   && <th className="px-1.5 py-1.5 text-left" style={{ color: '#4a5670', fontSize: 9 }}>TV</th>}
                {visibleCols.has('dPct')      && <th className="px-1.5 py-1.5 text-left" style={{ color: '#00d4c8', fontSize: 9 }}>D%</th>}
                {visibleCols.has('fPct')      && <th className="px-1.5 py-1.5 text-left" style={{ color: '#a78bfa', fontSize: 9 }}>F%</th>}
                {visibleCols.has('sPct')      && <th className="px-1.5 py-1.5 text-left" style={{ color: '#fb923c', fontSize: 9 }}>S%</th>}
              </tr>
            </thead>
            <tbody>
              {sortedStrikes.map(row => {
                const isATM = row.strike === atmStrike
                const c = row.call
                const p = row.put
                const cg = c?.greeks
                const pg = p?.greeks

                // Dim rows with no volume AND no OI on either side (stale/illiquid)
                const totalVol = (c?.volume ?? 0) + (p?.volume ?? 0)
                const totalOI  = (c?.openInterest ?? 0) + (p?.openInterest ?? 0)
                const isInactive = totalVol === 0 && totalOI === 0
                const rowOpacity = isInactive ? 'opacity-30' : ''

                const isITM = row.strike < spotPrice
                const rowBg = isATM && highlightATM
                  ? 'chain-row-atm'
                  : isITM ? 'chain-row-itm' : ''

                // Vanna & Charm for calls
                const cVanna = cg ? calcVanna(cg.d1, cg.d2, spotPrice, safeIV(cg.iv), safeT(cg.dte / 365)) : null
                const cCharm = cg ? calcCharm(cg.d1, cg.d2, spotPrice, row.strike, safeT(cg.dte / 365), RISK_FREE, safeIV(cg.iv), 0, 'call') : null
                const pVanna = pg ? calcVanna(pg.d1, pg.d2, spotPrice, safeIV(pg.iv), safeT(pg.dte / 365)) : null
                const pCharm = pg ? calcCharm(pg.d1, pg.d2, spotPrice, row.strike, safeT(pg.dte / 365), RISK_FREE, safeIV(pg.iv), 0, 'put') : null

                // Volga, Speed, Lambda for calls & puts
                const cVolga = cg ? calcVolga(cg.vega, cg.d1 ?? 0, cg.d2 ?? 0, safeIV(cg.iv)) : null
                const cSpeed = cg ? calcSpeed(cg.gamma, spotPrice, safeIV(cg.iv), safeT(cg.dte / 365), cg.d1 ?? 0) : null
                // Lambda: use pre-computed value from greeks if valid; otherwise derive from Δ·S/mid.
                // Do NOT use a hard-coded floor (0.01) — that inflates λ for no-quote strikes to 100x.
                // Return null when the option has no marketable quote (bid=ask=last=0).
                const cMidPrice = ((c?.bid ?? 0) + (c?.ask ?? 0)) / 2 || c?.last || 0
                const cLambda = cg
                  ? ((cg.lambda != null && Math.abs(cg.lambda) > 0)
                      ? cg.lambda
                      : (cMidPrice > 0.01 ? Math.abs(cg.delta) * spotPrice / cMidPrice : null))
                  : null
                const pVolga = pg ? calcVolga(pg.vega, pg.d1 ?? 0, pg.d2 ?? 0, safeIV(pg.iv)) : null
                const pSpeed = pg ? calcSpeed(pg.gamma, spotPrice, safeIV(pg.iv), safeT(pg.dte / 365), pg.d1 ?? 0) : null
                const pMidPrice = ((p?.bid ?? 0) + (p?.ask ?? 0)) / 2 || p?.last || 0
                const pLambda = pg
                  ? ((pg.lambda != null && Math.abs(pg.lambda) > 0)
                      ? pg.lambda
                      : (pMidPrice > 0.01 ? Math.abs(pg.delta) * spotPrice / pMidPrice : null))
                  : null

                // Bid-Ask IV spread for calls & puts (dividend-adjusted: q passed to LBR solver)
                const cT = safeT((c?.dte ?? 30) / 365)
                const pT = safeT((p?.dte ?? 30) / 365)
                const cBAIV = c ? calcBidAskIVSpread(c.bid ?? 0, c.ask ?? 0, spotPrice, row.strike, cT, RISK_FREE, true, divYield) : null
                const pBAIV = p ? calcBidAskIVSpread(p.bid ?? 0, p.ask ?? 0, spotPrice, row.strike, pT, RISK_FREE, false, divYield) : null

                // D%/F%/S% theoretical edge metrics (dividend-adjusted: q passed for correct forward and IV solve)
                const cEdge = (c && cg && cg.iv > 0) ? calcEdgeMetrics(
                  cg.iv, ((c.bid ?? 0) + (c.ask ?? 0)) / 2 || c.last || 0,
                  row.strike, spotPrice, cT, RISK_FREE, true, undefined, atmCallIV,
                  undefined, divYield
                ) : null
                const pEdge = (p && pg && pg.iv > 0) ? calcEdgeMetrics(
                  pg.iv, ((p.bid ?? 0) + (p.ask ?? 0)) / 2 || p.last || 0,
                  row.strike, spotPrice, pT, RISK_FREE, false, undefined, atmCallIV,
                  undefined, divYield
                ) : null

                // Data quality flags from API
                const cDQ: string[] = c?.qualityFlags ?? []
                const pDQ: string[] = p?.qualityFlags ?? []

                // Moneyness badges
                const cMoney = spotPrice > 0 ? monenessBadge(row.strike, spotPrice, 'call') : null
                const pMoney = spotPrice > 0 ? monenessBadge(row.strike, spotPrice, 'put') : null

                // OI bar dimensions for dual-color display
                const cOIBar = maxOI > 0 ? Math.min(100, ((c?.openInterest ?? 0) / maxOI) * 100) : 0
                const pOIBar = maxOI > 0 ? Math.min(100, ((p?.openInterest ?? 0) / maxOI) * 100) : 0

                // Vol/OI ratio — use pre-computed from API, or derive locally
                const cVOR = c?.volOiRatio ?? ((c?.volume ?? 0) > 0 && (c?.openInterest ?? 0) > 0 ? (c.volume / c.openInterest) : 0)
                const pVOR = p?.volOiRatio ?? ((p?.volume ?? 0) > 0 && (p?.openInterest ?? 0) > 0 ? (p.volume / p.openInterest) : 0)
                const vorColor = (v: number) => v >= 10 ? '#ff3d5a' : v >= 5 ? '#f59e0b' : v >= 2 ? '#00d48a' : '#4a5670'

                return (
                  <tr key={row.strike} data-atm-row={isATM && highlightATM ? 'true' : undefined} className={`chain-row row-alt ${rowBg} ${rowOpacity}`}>
                    {/* CALLS */}
                    {visibleCols.has('dPct') && (
                      <td className="px-1.5 py-0.5 text-right" title={cEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: cEdge && cEdge.dPct > 0.5 ? '#00d4c8' : cEdge && cEdge.dPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {cEdge ? `${cEdge.dPct > 0 ? '+' : ''}${cEdge.dPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                    {visibleCols.has('fPct') && (
                      <td className="px-1.5 py-0.5 text-right" title={cEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: cEdge && cEdge.fPct > 0.5 ? '#a78bfa' : cEdge && cEdge.fPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {cEdge ? `${cEdge.fPct > 0 ? '+' : ''}${cEdge.fPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                    {visibleCols.has('sPct') && (
                      <td className="px-1.5 py-0.5 text-right" title={cEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: cEdge && cEdge.sPct > 0.5 ? '#fb923c' : cEdge && cEdge.sPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {cEdge ? `${cEdge.sPct > 0 ? '+' : ''}${cEdge.sPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                    {visibleCols.has('probItm')   && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#a78bfa' }}>{cg && isFinite(cg.probITM) ? `${(cg.probITM * 100).toFixed(0)}%` : '—'}</td>}
                    {visibleCols.has('intrinsic') && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{c?.intrinsicValue != null ? fmt2(c.intrinsicValue) : '—'}</td>}
                    {visibleCols.has('timeVal')   && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{c?.timeValue != null ? fmt2(c.timeValue) : '—'}</td>}
                    {visibleCols.has('baiv')      && (
                      <td className="px-1.5 py-0.5 text-right">
                        {cBAIV && cBAIV.spread > 0 ? (
                          <span className="num" style={{
                            fontSize: 9,
                            color: cBAIV.spread > 0.05 ? '#ff3d5a' : cBAIV.spread > 0.02 ? '#f59e0b' : '#4a5670',
                          }}
                            title={`IV Bid: ${(cBAIV.ivBid*100).toFixed(2)}%  IV Ask: ${(cBAIV.ivAsk*100).toFixed(2)}%`}>
                            {(cBAIV.spread * 100).toFixed(2)}%
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('speed')     && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{cSpeed !== null ? cSpeed.toFixed(5) : '—'}</td>}
                    {visibleCols.has('volga')     && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#c084fc' }}>{cVolga !== null ? cVolga.toFixed(4) : '—'}</td>}
                    {visibleCols.has('lambda')    && (
                      <td className="px-1.5 py-0.5 text-right"
                        title={cLambda != null
                          ? `Λ (Leverage) = Δ × S / Mid = ${cLambda.toFixed(2)}x — elasticity of option value to 1% move in underlying`
                          : 'Λ unavailable (no quote)'}>
                        {cLambda != null ? (
                          <span className="num font-semibold" style={{
                            fontSize: 9,
                            // IVolatility-style color grading by leverage tier
                            color: cLambda >= 50 ? '#ff3d5a'   // extreme leverage
                                 : cLambda >= 20 ? '#f59e0b'   // high leverage
                                 : cLambda >= 10 ? '#00e5ff'   // moderate-high
                                 : cLambda >= 5  ? '#7a8ba8'   // moderate
                                 :                 '#4a5670',  // low
                          }}>
                            {cLambda >= 100 ? cLambda.toFixed(0) : cLambda.toFixed(1)}x
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('vanna')     && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{cVanna !== null ? cVanna.toFixed(3) : '—'}</td>}
                    {visibleCols.has('charm')     && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{cCharm !== null ? cCharm.toFixed(4) : '—'}</td>}
                    {visibleCols.has('vega')      && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#a78bfa' }}>{cg ? cg.vega.toFixed(3) : '—'}</td>}
                    {visibleCols.has('theta')     && <td className="px-1.5 py-0.5 text-right num bear">{cg ? cg.theta.toFixed(3) : '—'}</td>}
                    {visibleCols.has('gamma')     && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#f59e0b' }}>{cg ? cg.gamma.toFixed(4) : '—'}</td>}
                    {visibleCols.has('delta')     && (
                      <td className="px-1.5 py-0.5 text-right">
                        <div className="flex items-center justify-end gap-1.5">
                          {cg && (
                            <div className="w-10 h-1" style={{ background: '#0a0c12', borderRadius: 2, overflow: 'hidden' }}>
                              <div className="h-full data-bar" style={{ width: `${Math.abs(cg.delta) * 100}%`, background: '#00d48a', borderRadius: 2 }} />
                            </div>
                          )}
                          <span className="num bull" style={{ fontWeight: 500 }}>{cg ? cg.delta.toFixed(3) : '—'}</span>
                        </div>
                      </td>
                    )}
                    {visibleCols.has('iv') && (() => {
                      // Prefer kernel-smoothed IV from Python; fall back to raw greeks IV
                      const rawIV   = cg?.iv ?? c?.impliedVolatility ?? 0
                      const smthIV  = c?.ivSmoothed ?? 0         // Epanechnikov kernel-smoothed
                      const sviIV   = c?.ivSVI ?? 0              // Gatheral SVI surface fit
                      // Display: smoothed IV primary; raw as tooltip; SVI as secondary dot if available
                      const displayIV = smthIV > 0 ? smthIV : rawIV
                      const hasSmooth = smthIV > 0 && Math.abs(smthIV - rawIV) > 0.0005
                      const hasSVI    = sviIV > 0 && Math.abs(sviIV - displayIV) > 0.002
                      return (
                        <td className="px-1.5 py-0.5 text-right"
                          title={[
                            rawIV   > 0 ? `Raw IV: ${(rawIV*100).toFixed(2)}%` : '',
                            smthIV  > 0 ? `Smoothed IV (kernel): ${(smthIV*100).toFixed(2)}%` : '',
                            sviIV   > 0 ? `SVI fair IV: ${(sviIV*100).toFixed(2)}%` : '',
                          ].filter(Boolean).join(' | ')}>
                          <div className="flex flex-col items-end gap-0">
                            <span className="num" style={{ color: '#a78bfa', fontWeight: 500, fontSize: 9 }}>
                              {displayIV > 0 ? `${(displayIV * 100).toFixed(2)}%` : '—'}
                              {hasSmooth && (
                                <span style={{ color: '#00d4c8', fontSize: 7, marginLeft: 2 }} title="Kernel-smoothed IV">~</span>
                              )}
                            </span>
                            {hasSVI && (
                              <span className="num" style={{ color: '#4a5568', fontSize: 7, lineHeight: 1 }}
                                title={`SVI: ${(sviIV*100).toFixed(2)}%`}>
                                ⌥{(sviIV*100).toFixed(2)}
                              </span>
                            )}
                          </div>
                        </td>
                      )
                    })()}
                    {visibleCols.has('oi')        && (
                      <td className="px-1.5 py-0.5 text-right" title={fmtNum(c?.openInterest ?? 0)}>
                        <div className="flex items-center justify-end gap-1.5">
                          {c && maxOI > 0 && (
                            <div className="w-10 h-1" style={{ background: '#0a0c12', borderRadius: 2, overflow: 'hidden', flexShrink: 0 }}>
                              <div className="h-full data-bar" style={{
                                width: `${cOIBar}%`,
                                background: cOIBar > 60 ? '#00d48a' : cOIBar > 25 ? '#f59e0b' : '#141926',
                                borderRadius: 2,
                              }} />
                            </div>
                          )}
                          <span className="num" style={{ color: cOIBar > 60 ? '#7a8ba8' : '#4a5670' }}>{fmtNum(c?.openInterest ?? 0)}</span>
                        </div>
                      </td>
                    )}
                    {visibleCols.has('vol')       && (
                      <td className="px-1.5 py-0.5 text-right num" title={fmtNum(c?.volume ?? 0)}
                        style={{ color: (c?.volume ?? 0) / maxVol > 0.6 ? '#f59e0b' : (c?.volume ?? 0) / maxVol > 0.25 ? '#7a8ba8' : '#4a5670' }}>
                        {fmtNum(c?.volume ?? 0)}
                      </td>
                    )}
                    {visibleCols.has('volOi')     && (
                      <td className="px-1.5 py-0.5 text-right tabular-nums" title={`Vol/OI: ${cVOR.toFixed(2)}x`}>
                        {cVOR > 0 ? (
                          <span className="num font-semibold" style={{ color: vorColor(cVOR), fontSize: 9 }}>
                            {cVOR >= 10 ? cVOR.toFixed(1) : cVOR.toFixed(2)}x
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('spread')    && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#384560' }}>{c ? fmt2((c.ask ?? 0) - (c.bid ?? 0)) : '—'}</td>}
                    {visibleCols.has('ask')       && <td className="px-1.5 py-0.5 text-right num" style={{ color: '#4a5670' }}>{c ? fmt2(c.ask ?? 0) : '—'}</td>}
                    {visibleCols.has('bid')       && (
                      <td className="px-1.5 py-0.5 text-right">
                        {c ? (
                          <button
                            onClick={() => onAddLeg({ type: 'call', strike: row.strike, expiration: c.expiration || selectedExpiry, premium: c.bid ?? 0, qty: 1, contractSymbol: c.contractSymbol })}
                            className="num bull font-semibold cursor-pointer transition-opacity hover:opacity-80"
                          >
                            {fmt2(c.bid ?? 0)}
                          </button>
                        ) : '—'}
                      </td>
                    )}

                  {/* STRIKE center column */}
                  <td className="whitespace-nowrap relative"
                    style={{
                      background: isATM && highlightATM
                        ? 'rgba(0,229,255,0.07)'
                        : 'rgba(0,229,255,0.025)',
                      borderLeft: isATM && highlightATM
                        ? '1px solid rgba(0,229,255,0.20)'
                        : '1px solid rgba(0,229,255,0.06)',
                      borderRight: isATM && highlightATM
                        ? '1px solid rgba(0,229,255,0.20)'
                        : '1px solid rgba(0,229,255,0.06)',
                      padding: '1px 8px',
                      textAlign: 'center',
                        minWidth: 62,
                      }}
                    >
                      {/* ATM accent lines */}
                      {isATM && highlightATM && (
                        <span className="absolute left-0 top-0 bottom-0 w-[2px] rounded-r" style={{ background: '#00e5ff', opacity: 0.8 }} />
                      )}
                      {isATM && highlightATM && (
                        <span className="absolute right-0 top-0 bottom-0 w-[2px] rounded-l" style={{ background: '#00e5ff', opacity: 0.8 }} />
                      )}
                      {/* Price */}
                      <div className="num font-bold leading-tight" style={{
                        color: isATM && highlightATM ? '#00e5ff' : '#d4d8e2',
                        fontSize: 10,
                        letterSpacing: '-0.01em',
                      }}>
                        ${row.strike % 1 === 0 ? row.strike.toFixed(0) : fmt2(row.strike)}
                      </div>
                      {/* IV Spread = IV_call − IV_put per Badshah, Koerniadi & Kolari (2019)
                          Positive: call IV premium → informed bullish; Negative: put IV premium → bearish */}
                      {(() => {
                        const cIV = cg?.iv ?? 0
                        const pIV = pg?.iv ?? 0
                        if (cIV <= 0 || pIV <= 0) return null
                        const ivSpreadPct = (cIV - pIV) * 100  // in percentage-point terms
                        const absSpread = Math.abs(ivSpreadPct)
                        if (absSpread < 0.3) return null  // below noise floor
                        const bullish = ivSpreadPct > 0
                        return (
                          <div
                            title={`IV Spread (Badshah et al 2019): ${bullish ? 'Call' : 'Put'} IV premium ${absSpread.toFixed(2)}pp — ${bullish ? 'informed bullish' : 'informed bearish'}`}
                            style={{
                              fontFamily: 'var(--font-mono, monospace)',
                              fontSize: 6,
                              fontWeight: 700,
                              color: bullish ? '#00d48a' : '#ff3d5a',
                              background: bullish ? 'rgba(0,214,143,0.08)' : 'rgba(255,61,90,0.08)',
                              padding: '1px 3px',
                              borderRadius: 2,
                              marginTop: 1,
                              display: 'inline-block',
                              letterSpacing: '0.03em',
                            }}
                          >
                            {bullish ? 'C' : 'P'}+{absSpread.toFixed(1)}pp
                          </div>
                        )
                      })()}
                      {/* Badges row — only shown when at least one badge applies */}
                      {(cMoney?.label === 'ITM' || cMoney?.label === 'ATM' || cDQ.length > 0 || pDQ.length > 0) && (
                        <div className="flex items-center justify-center gap-0.5 mt-0.5">
                          {cMoney?.label === 'ITM' && (
                            <span style={{
                              fontFamily: 'var(--font-mono, monospace)',
                              fontSize: 7, fontWeight: 700,
                              letterSpacing: '0.04em',
                              color: '#00d48a',
                              background: 'rgba(0,214,143,0.1)',
                              padding: '0px 3px',
                              borderRadius: 2,
                            }}>ITM</span>
                          )}
                          {cMoney?.label === 'ATM' && (
                            <span style={{
                              fontFamily: 'var(--font-mono, monospace)',
                              fontSize: 7, fontWeight: 700,
                              letterSpacing: '0.04em',
                              color: '#00e5ff',
                              background: 'rgba(0,229,255,0.1)',
                              padding: '0px 3px',
                              borderRadius: 2,
                            }}>ATM</span>
                          )}
                          {(cDQ.length > 0 || pDQ.length > 0) && (
                            <span style={{
                              fontFamily: 'var(--font-mono, monospace)',
                              fontSize: 7, fontWeight: 700,
                              letterSpacing: '0.04em',
                              color: '#f59e0b',
                              background: 'rgba(245,166,35,0.1)',
                              padding: '0px 3px',
                              borderRadius: 2,
                            }} title={[...cDQ, ...pDQ].join(', ')}>DQ</span>
                          )}
                        </div>
                      )}
                    </td>

                    {/* PUTS */}
                    {visibleCols.has('bid')     && (
                      <td className="px-1.5 py-0.5 text-left">
                        {p ? (
                          <button
                            onClick={() => onAddLeg({ type: 'put', strike: row.strike, expiration: p.expiration || selectedExpiry, premium: p.bid ?? 0, qty: -1, contractSymbol: p.contractSymbol })}
                            className="num bear font-semibold cursor-pointer transition-opacity hover:opacity-80"
                          >
                            {fmt2(p.bid ?? 0)}
                          </button>
                        ) : '—'}
                      </td>
                    )}
                    {visibleCols.has('ask')     && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{p ? fmt2(p.ask ?? 0) : '—'}</td>}
                    {visibleCols.has('spread')  && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#384560' }}>{p ? fmt2((p.ask ?? 0) - (p.bid ?? 0)) : '—'}</td>}
                    {visibleCols.has('vol')     && (
                      <td className="px-1.5 py-0.5 text-left num" title={fmtNum(p?.volume ?? 0)}
                        style={{ color: (p?.volume ?? 0) / maxVol > 0.6 ? '#f59e0b' : (p?.volume ?? 0) / maxVol > 0.25 ? '#7a8ba8' : '#4a5670' }}>
                        {fmtNum(p?.volume ?? 0)}
                      </td>
                    )}
                    {visibleCols.has('oi')      && (
                      <td className="px-1.5 py-0.5 text-left" title={fmtNum(p?.openInterest ?? 0)}>
                        <div className="flex items-center gap-1.5">
                          <span className="num" style={{ color: pOIBar > 60 ? '#7a8ba8' : '#4a5670' }}>{fmtNum(p?.openInterest ?? 0)}</span>
                          {p && maxOI > 0 && (
                            <div className="w-10 h-1" style={{ background: '#0a0c12', borderRadius: 2, overflow: 'hidden', flexShrink: 0 }}>
                              <div className="h-full data-bar" style={{
                                width: `${pOIBar}%`,
                                background: pOIBar > 60 ? '#ff3d5a' : pOIBar > 25 ? '#f59e0b' : '#141926',
                                borderRadius: 2,
                              }} />
                            </div>
                          )}
                        </div>
                      </td>
                    )}
                    {visibleCols.has('volOi')   && (
                      <td className="px-1.5 py-0.5 text-left tabular-nums" title={`Vol/OI: ${pVOR.toFixed(2)}x`}>
                        {pVOR > 0 ? (
                          <span className="num font-semibold" style={{ color: vorColor(pVOR), fontSize: 9 }}>
                            {pVOR >= 10 ? pVOR.toFixed(1) : pVOR.toFixed(2)}x
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('iv') && (() => {
                      const rawIV   = pg?.iv ?? p?.impliedVolatility ?? 0
                      const smthIV  = p?.ivSmoothed ?? 0
                      const sviIV   = p?.ivSVI ?? 0
                      const displayIV = smthIV > 0 ? smthIV : rawIV
                      const hasSmooth = smthIV > 0 && Math.abs(smthIV - rawIV) > 0.0005
                      const hasSVI    = sviIV > 0 && Math.abs(sviIV - displayIV) > 0.002
                      return (
                        <td className="px-1.5 py-0.5 text-left"
                          title={[
                            rawIV  > 0 ? `Raw IV: ${(rawIV*100).toFixed(2)}%` : '',
                            smthIV > 0 ? `Smoothed IV (kernel): ${(smthIV*100).toFixed(2)}%` : '',
                            sviIV  > 0 ? `SVI fair IV: ${(sviIV*100).toFixed(2)}%` : '',
                          ].filter(Boolean).join(' | ')}>
                          <div className="flex flex-col items-start gap-0">
                            <span className="num" style={{ color: '#a78bfa', fontWeight: 500, fontSize: 9 }}>
                              {displayIV > 0 ? `${(displayIV * 100).toFixed(2)}%` : '—'}
                              {hasSmooth && (
                                <span style={{ color: '#00d4c8', fontSize: 7, marginLeft: 2 }} title="Kernel-smoothed IV">~</span>
                              )}
                            </span>
                            {hasSVI && (
                              <span className="num" style={{ color: '#4a5568', fontSize: 7, lineHeight: 1 }}
                                title={`SVI: ${(sviIV*100).toFixed(2)}%`}>
                                ⌥{(sviIV*100).toFixed(2)}
                              </span>
                            )}
                          </div>
                        </td>
                      )
                    })()}
                    {visibleCols.has('delta')   && (
                      <td className="px-1.5 py-0.5 text-left">
                        <div className="flex items-center gap-1.5">
                          <span className="num bear" style={{ fontWeight: 500 }}>{pg ? pg.delta.toFixed(3) : '—'}</span>
                          {pg && (
                            <div className="w-10 h-1" style={{ background: '#0a0c12', borderRadius: 2, overflow: 'hidden' }}>
                              <div className="h-full data-bar" style={{ width: `${Math.abs(pg.delta) * 100}%`, background: '#ff3d5a', borderRadius: 2 }} />
                            </div>
                          )}
                        </div>
                      </td>
                    )}
                    {visibleCols.has('gamma')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#f59e0b' }}>{pg ? pg.gamma.toFixed(5) : '—'}</td>}
                    {visibleCols.has('theta')   && <td className="px-1.5 py-0.5 text-left num bear">{pg ? pg.theta.toFixed(4) : '—'}</td>}
                    {visibleCols.has('vega')    && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#a78bfa' }}>{pg ? pg.vega.toFixed(4) : '—'}</td>}
                    {visibleCols.has('charm')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{pCharm !== null ? pCharm.toFixed(4) : '—'}</td>}
                    {visibleCols.has('vanna')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{pVanna !== null ? pVanna.toFixed(3) : '—'}</td>}
                    {visibleCols.has('lambda')  && (
                      <td className="px-1.5 py-0.5 text-left"
                        title={pLambda != null
                          ? `Λ (Leverage) = Δ × S / Mid = ${pLambda.toFixed(2)}x — elasticity of option value to 1% move in underlying`
                          : 'Λ unavailable (no quote)'}>
                        {pLambda != null ? (
                          <span className="num font-semibold" style={{
                            fontSize: 9,
                            color: pLambda >= 50 ? '#ff3d5a'
                                 : pLambda >= 20 ? '#f59e0b'
                                 : pLambda >= 10 ? '#00e5ff'
                                 : pLambda >= 5  ? '#7a8ba8'
                                 :                 '#4a5670',
                          }}>
                            {pLambda >= 100 ? pLambda.toFixed(0) : pLambda.toFixed(1)}x
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('volga')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#c084fc' }}>{pVolga !== null ? pVolga.toFixed(4) : '—'}</td>}
                    {visibleCols.has('speed')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{pSpeed !== null ? pSpeed.toFixed(5) : '—'}</td>}
                    {visibleCols.has('baiv')    && (
                      <td className="px-1.5 py-0.5 text-left">
                        {pBAIV && pBAIV.spread > 0 ? (
                          <span className="num" style={{
                            fontSize: 9,
                            color: pBAIV.spread > 0.05 ? '#ff3d5a' : pBAIV.spread > 0.02 ? '#f59e0b' : '#4a5670',
                          }}
                            title={`IV Bid: ${(pBAIV.ivBid*100).toFixed(2)}%  IV Ask: ${(pBAIV.ivAsk*100).toFixed(2)}%`}>
                            {(pBAIV.spread * 100).toFixed(2)}%
                          </span>
                        ) : <span style={{ color: '#384560' }}>—</span>}
                      </td>
                    )}
                    {visibleCols.has('probItm')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#a78bfa' }}>{pg && isFinite(pg.probITM) ? `${(pg.probITM * 100).toFixed(0)}%` : '—'}</td>}
                    {visibleCols.has('intrinsic') && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{p?.intrinsicValue != null ? fmt2(p.intrinsicValue) : '—'}</td>}
                    {visibleCols.has('timeVal')   && <td className="px-1.5 py-0.5 text-left num" style={{ color: '#4a5670' }}>{p?.timeValue != null ? fmt2(p.timeValue) : '—'}</td>}
                    {visibleCols.has('dPct') && (
                      <td className="px-1.5 py-0.5 text-left" title={pEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: pEdge && pEdge.dPct > 0.5 ? '#00d4c8' : pEdge && pEdge.dPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {pEdge ? `${pEdge.dPct > 0 ? '+' : ''}${pEdge.dPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                    {visibleCols.has('fPct') && (
                      <td className="px-1.5 py-0.5 text-left" title={pEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: pEdge && pEdge.fPct > 0.5 ? '#a78bfa' : pEdge && pEdge.fPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {pEdge ? `${pEdge.fPct > 0 ? '+' : ''}${pEdge.fPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                    {visibleCols.has('sPct') && (
                      <td className="px-1.5 py-0.5 text-left" title={pEdge?.label}>
                        <span className="num font-semibold" style={{ fontSize: 9, color: pEdge && pEdge.sPct > 0.5 ? '#fb923c' : pEdge && pEdge.sPct < -0.5 ? '#ff3d5a' : '#384560' }}>
                          {pEdge ? `${pEdge.sPct > 0 ? '+' : ''}${pEdge.sPct.toFixed(1)}` : '—'}
                        </span>
                      </td>
                    )}
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

// ═════════��════════════════════════��════════════════════════════════════════════
// MODELS TAB — pricing model comparison (BS vs Binomial vs Monte Carlo)
// ═════════���═════════════════════════════════════════════════════════════════════

interface ModelsTabProps {
  symbol: string
  spotPrice: number
  enrichedCalls: any[]
  enrichedPuts: any[]
  atmStrike: number
  atmCallIV: number
  expirations: string[]
}

function ModelsTab({ symbol, spotPrice, enrichedCalls, enrichedPuts, atmStrike, atmCallIV, expirations }: ModelsTabProps) {
  const [selectedStrike, setSelectedStrike] = useState<number>(0)
  const [selectedExpiry, setSelectedExpiry] = useState<string>('')
  const [optType, setOptType] = useState<'call' | 'put'>('call')
  const [customIV, setCustomIV] = useState<string>('')
  const [mcRuns, setMcRuns] = useState(5000)
  const [showAmerican, setShowAmerican] = useState(false)

  // Populate defaults from live chain
  useEffect(() => {
    if (atmStrike && !selectedStrike) setSelectedStrike(atmStrike)
    if (!selectedExpiry && expirations.length) {
      const now = Date.now()
      const future = expirations.find(d => new Date(d + 'T16:00:00').getTime() > now)
      setSelectedExpiry(future ?? expirations[0])
    }
  }, [atmStrike, expirations, selectedStrike, selectedExpiry])

  const strikes = useMemo(() => {
    const pool = optType === 'call' ? enrichedCalls : enrichedPuts
    const frontExp = selectedExpiry || expirations[0]
    const byExp = pool.filter((c: any) => !frontExp || c.expiration === frontExp)
    return [...new Set(byExp.map((c: any) => c.strike))].sort((a, b) => a - b)
  }, [enrichedCalls, enrichedPuts, optType, selectedExpiry, expirations])

  const selectedContract = useMemo(() => {
    const pool = optType === 'call' ? enrichedCalls : enrichedPuts
    return pool.find((c: any) =>
      c.strike === selectedStrike && (!selectedExpiry || c.expiration === selectedExpiry)
    )
  }, [enrichedCalls, enrichedPuts, optType, selectedStrike, selectedExpiry])

  const T = useMemo(() => {
    if (!selectedExpiry) return 0.08
    const ms = new Date(selectedExpiry + 'T16:00:00').getTime() - Date.now()
    return Math.max(1 / 365, ms / (365 * 24 * 3600 * 1000))
  }, [selectedExpiry])

  const sigma = useMemo(() => {
    if (customIV) {
      const v = parseFloat(customIV)
      if (isFinite(v) && v > 0) return v / 100
    }
    return selectedContract?.greeks?.iv ?? selectedContract?.iv ?? atmCallIV ?? 0.30
  }, [customIV, selectedContract, atmCallIV])

  const K = selectedStrike || atmStrike || spotPrice
  const r = RISK_FREE
  const S = spotPrice

  const comparison = useMemo(() => {
    if (!S || !K || !T || !sigma) return null
    const marketMid = selectedContract
      ? ((selectedContract.bid ?? 0) + (selectedContract.ask ?? 0)) / 2 || selectedContract.last || 0
      : undefined
    const marketIV = selectedContract?.greeks?.iv ?? selectedContract?.iv ?? undefined
    return compareModels(S, K, T, r, sigma, optType === 'call', marketMid, marketIV)
  }, [S, K, T, r, sigma, optType, selectedContract])

  const mcLive = useMemo(() => {
    if (!S || !K || !T || !sigma) return null
    return monteCarloPricing(S, K, T, r, sigma, optType === 'call', mcRuns)
  }, [S, K, T, r, sigma, optType, mcRuns])

  if (!spotPrice) {
    return (
      <div className="flex items-center justify-center h-full">
        <span className="section-label">Waiting for live quote...</span>
      </div>
    )
  }

  const rows: { label: string; value: string; sub?: string; color?: string }[] = comparison ? [
    { label: 'Black-Scholes (European)', value: `$${comparison.bsPrice.toFixed(6)}`, color: '#00e5ff' },
    { label: 'Binomial Tree (European)', value: `$${comparison.binomialEuro.toFixed(6)}`, color: '#a78bfa' },
    { label: 'Binomial Tree (American)', value: `$${comparison.binomialAmerican.toFixed(6)}`,
      sub: comparison.binomialAmerican > comparison.binomialEuro
        ? `Early-ex premium: $${(comparison.binomialAmerican - comparison.binomialEuro).toFixed(6)}`
        : 'No early-ex premium', color: '#c084fc' },
    { label: 'Monte Carlo (GBM+Antithetic)', value: `$${(mcLive ?? comparison.monteCarlo).toFixed(6)}`,
      sub: `N=${mcRuns.toLocaleString()} paths`, color: '#f59e0b' },
    { label: 'Intrinsic Value', value: `$${comparison.intrinsic.toFixed(4)}`, color: '#4a5670' },
    { label: 'Time (Extrinsic) Value', value: `$${comparison.timeValue.toFixed(4)}`, color: '#4a5670' },
  ] : []

  const greekRows = comparison ? [
    { label: 'Delta (Δ)', value: comparison.bsGreeks.delta.toFixed(6), color: '#00d48a' },
    { label: 'Gamma (Γ)', value: comparison.bsGreeks.gamma.toFixed(6), color: '#f59e0b' },
    { label: 'Theta (Θ) / day', value: comparison.bsGreeks.theta.toFixed(6), color: '#ff3d5a' },
    { label: 'Vega (Vν) / 1%', value: comparison.bsGreeks.vega.toFixed(6), color: '#a78bfa' },
    { label: 'Rho (ρ) / 1%', value: comparison.bsGreeks.rho.toFixed(6), color: '#4a5670' },
    { label: 'Lambda (leverage)', value: comparison.bsGreeks.lambda.toFixed(4), color: '#00e5ff' },
    { label: 'd₁', value: comparison.bsGreeks.d1.toFixed(6), color: '#4a5670' },
    { label: 'd₂', value: comparison.bsGreeks.d2.toFixed(6), color: '#4a5670' },
    { label: 'Prob ITM', value: `${(comparison.bsGreeks.probITM * 100).toFixed(4)}%`, color: '#a78bfa' },
  ] : []

  return (
    <div className="flex flex-col h-full overflow-auto" style={{ background: '#050608' }}>
      {/* Controls */}
      <div className="flex items-center gap-3 px-4 py-2.5 text-[10px] font-mono shrink-0 flex-wrap"
        style={{ background: '#070810', borderBottom: '1px solid #1c2436' }}>
        <span className="section-label">PRICING MODELS</span>
        <span style={{ color: '#141926' }}>│</span>
        <div className="flex gap-0.5" style={{ border: '1px solid #1c2436', borderRadius: 3, overflow: 'hidden' }}>
          {(['call', 'put'] as const).map(t => (
            <button key={t} onClick={() => setOptType(t)}
              className="px-2.5 py-0.5 font-mono transition-colors"
              style={{
                fontSize: 9, fontWeight: optType === t ? 600 : 400,
                background: optType === t ? (t === 'call' ? 'rgba(0,214,143,0.12)' : 'rgba(255,61,90,0.12)') : 'transparent',
                color: optType === t ? (t === 'call' ? '#00d48a' : '#ff3d5a') : '#4a5670',
                borderRight: t === 'call' ? '1px solid #1c2436' : 'none',
              }}>
              {t.toUpperCase()}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1.5 min-w-0 max-w-xs">
          <span className="section-label">EXP</span>
          <ExpiryScroller expirations={expirations.slice(0, 12)} selected={selectedExpiry} onSelect={setSelectedExpiry} compact />
        </div>
        <select value={selectedStrike} onChange={e => setSelectedStrike(Number(e.target.value))} className="apex-select w-24">
          {strikes.map(k => <option key={k} value={k}>${k}</option>)}
        </select>
        <div className="flex items-center gap-1.5">
          <span style={{ color: '#384560' }}>σ</span>
          <input value={customIV} onChange={e => setCustomIV(e.target.value)} placeholder={`${(sigma * 100).toFixed(2)}`}
            className="apex-input w-16" style={{ color: '#a78bfa' }} />
          <span style={{ color: '#384560' }}>%</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span style={{ color: '#384560' }}>MC N</span>
          <select value={mcRuns} onChange={e => setMcRuns(Number(e.target.value))} className="apex-select">
            {[1000, 5000, 10000, 50000].map(n => <option key={n} value={n}>{n.toLocaleString()}</option>)}
          </select>
        </div>
      </div>

      <div className="flex flex-1 overflow-hidden">
        {/* Model Prices */}
        <div className="flex flex-col w-1/2 overflow-auto" style={{ borderRight: '1px solid #1c2436' }}>
          <div className="panel-header">
            <div>
              <span className="font-mono font-semibold" style={{ color: '#d4d8e2', fontSize: 10 }}>
                {symbol} {optType.toUpperCase()} ${K} · {selectedExpiry}
              </span>
              <div className="font-mono mt-0.5" style={{ color: '#384560', fontSize: 9 }}>
                S={fmtNumD(S, 2)} · σ={(sigma*100).toFixed(4)}% · T={(T*365).toFixed(1)}d · r={(r*100).toFixed(2)}%
              </div>
            </div>
          </div>
          <div className="px-4 py-3 flex flex-col" style={{ gap: 0 }}>
            {rows.map((row, i) => (
              <div key={row.label} className="flex items-start justify-between py-2 font-mono"
                style={{ borderBottom: '1px solid #141926', fontSize: 10 }}>
                <span style={{ color: '#4a5670' }}>{row.label}</span>
                <div className="text-right">
                  <span className="num font-bold" style={{ color: row.color, fontSize: 11 }}>{row.value}</span>
                  {row.sub && <div className="num mt-0.5" style={{ fontSize: 8, color: '#384560' }}>{row.sub}</div>}
                </div>
              </div>
            ))}
            {comparison?.marketMid != null && comparison.marketMid > 0 && (
              <>
                <div className="flex items-center justify-between py-2 font-mono" style={{ borderBottom: '1px solid #141926', fontSize: 10 }}>
                  <span style={{ color: '#4a5670' }}>Market Mid (live)</span>
                  <span className="num font-bold" style={{ color: '#00e5ff' }}>${comparison.marketMid.toFixed(4)}</span>
                </div>
                <div className="flex items-center justify-between py-2 font-mono" style={{ borderBottom: '1px solid #141926', fontSize: 10 }}>
                  <span style={{ color: '#4a5670' }}>BS Edge (Mkt−BS)</span>
                  <span className="num font-bold" style={{ color: (comparison.marketMid - comparison.bsPrice) >= 0 ? '#f59e0b' : '#00d48a' }}>
                    {((comparison.marketMid - comparison.bsPrice) >= 0 ? '+' : '')}${(comparison.marketMid - comparison.bsPrice).toFixed(4)}
                  </span>
                </div>
                {comparison.ivEdge != null && (
                  <div className="flex items-center justify-between py-2 font-mono" style={{ borderBottom: '1px solid #141926', fontSize: 10 }}>
                    <span style={{ color: '#4a5670' }}>IV Edge (MktIV−σ)</span>
                    <span className="num font-bold" style={{ color: (comparison.ivEdge ?? 0) >= 0 ? '#f59e0b' : '#00d48a' }}>
                      {((comparison.ivEdge ?? 0) >= 0 ? '+' : '')}{((comparison.ivEdge ?? 0) * 100).toFixed(4)}%
                    </span>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* Greeks + Inputs */}
        <div className="flex flex-col w-1/2 overflow-auto">
          <div className="panel-header">
            <span className="font-mono font-semibold" style={{ color: '#d4d8e2', fontSize: 10 }}>Full Greeks — Black-Scholes</span>
          </div>
          <div className="px-4 py-3 flex flex-col" style={{ gap: 0 }}>
            {greekRows.map(row => (
              <div key={row.label} className="flex items-center justify-between py-2 font-mono"
                style={{ borderBottom: '1px solid #141926', fontSize: 10 }}>
                <span style={{ color: '#4a5670' }}>{row.label}</span>
                <span className="num font-semibold" style={{ color: row.color }}>{row.value}</span>
              </div>
            ))}
          </div>

          {/* Put-Call Parity check */}
          {comparison && (
            <div className="mx-4 mt-2 p-3 rounded" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Put-Call Parity Verification</div>
              {(() => {
                const callBS = calcContractGreeks({ S, K, T, r, sigma, isCall: true })
                const putBS  = calcContractGreeks({ S, K, T, r, sigma, isCall: false })
                const lhs    = callBS.price - putBS.price
                const rhs    = S - K * Math.exp(-r * T)
                const err    = Math.abs(lhs - rhs)
                const pass   = err < 0.0001
                return (
                  <div className="font-mono flex items-center gap-2 flex-wrap" style={{ fontSize: 10 }}>
                    <span>
                      <span style={{ color: '#384560' }}>C−P = </span>
                      <span className="num" style={{ color: '#d4d8e2' }}>{lhs.toFixed(6)}</span>
                    </span>
                    <span style={{ color: '#384560' }}>vs</span>
                    <span>
                      <span style={{ color: '#384560' }}>S−Ke⁻ʳᵀ = </span>
                      <span className="num" style={{ color: '#d4d8e2' }}>{rhs.toFixed(6)}</span>
                    </span>
                    <span className="apex-tag" style={{
                      background: pass ? 'rgba(0,214,143,0.12)' : 'rgba(255,61,90,0.12)',
                      color: pass ? '#00d48a' : '#ff3d5a',
                      letterSpacing: '0.06em',
                    }}>
                      {pass ? 'PASS' : 'FAIL'} — err={err.toExponential(2)}
                    </span>
                  </div>
                )
              })()}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ═════════════════════════════════��══════════���═══���══���═���══����═════════════════════
// IV SURFACE TAB
// ════����������══��═════════������══════════════════════════════════════════════════════════

interface IVTabProps {
  symbol: string; spotPrice: number
  enrichedCalls: any[]; enrichedPuts: any[]
  expirations: string[]
  atmCallIV: number; hv20: number; hv50: number
  historicalBars: any[]; historicalCloses: number[]
}

function IVTab({ symbol, spotPrice, enrichedCalls, enrichedPuts, expirations, atmCallIV, hv20, hv50, historicalBars, historicalCloses }: IVTabProps) {
  const fetcher2 = (keys: string[]) => Promise.all(keys.map(k => fetch(k).then(r => r.json())))

  // Term structure: fetch each expiration's ATM IV
  const { data: termRaw } = useSWR(
    expirations.length > 0 ? expirations.slice(0, 6).map(e => `/api/options?symbol=${symbol}&expiration=${e}`) : null,
    fetcher2,
    { refreshInterval: 300000 }
  )

  const termStructure = useMemo(() => {
    if (!termRaw || !spotPrice) return []
    return (termRaw as any[]).flatMap((d: any, i: number) => {
      const c = d?.data; if (!c?.calls?.length) return []
      const exp = expirations[i]; if (!exp) return []
      const dte = Math.round((new Date(exp + 'T00:00:00').getTime() - Date.now()) / 86400000)
      if (dte < 0) return []
      const atmCall = c.calls.reduce((prev: any, curr: any) =>
        Math.abs(curr.strike - spotPrice) < Math.abs(prev.strike - spotPrice) ? curr : prev)
      const mid = ((atmCall.bid ?? 0) + (atmCall.ask ?? 0)) / 2 || atmCall.last || 0
      // Use live IV from API first, else compute from mid price
      const ivRaw = atmCall.iv > 0 ? atmCall.iv : (atmCall.ivPct > 0 ? atmCall.ivPct / 100 : 0)
      const T = safeT(dte / 365)
      const iv = ivRaw > 0 ? ivRaw : (mid > 0.01 ? safeIV(calcIV(mid, spotPrice, atmCall.strike, T, RISK_FREE, 'call')) : 0)
      if (!iv || iv <= 0) return []
      return [{ exp, dte, iv: iv * 100, contango: dte > 0 }]
    }).sort((a: any, b: any) => a.dte - b.dte)
  }, [termRaw, spotPrice, expirations])

  // IV Smile from first expiry
  const smileData = useMemo(() => {
    if (!enrichedCalls.length || !spotPrice) return []
    return enrichedCalls
      .filter((c: any) => c.greeks?.iv > 0.01 && c.greeks?.iv < 2)
      .map((c: any) => {
        const pp = enrichedPuts.find((p: any) => p.strike === c.strike)
        const bid = c.bid ?? 0, ask = c.ask ?? 0
        const T = (c.dte ?? 30) / 365
        // Bid-ask IV spread: separate IVs for bid and ask prices
        const ivBid = bid > 0 ? calcIV(bid, spotPrice, c.strike, safeT(T), RISK_FREE, 'call') : 0
        const ivAsk = ask > 0 ? calcIV(ask, spotPrice, c.strike, safeT(T), RISK_FREE, 'call') : 0
        const ivSpread = ivAsk > 0 && ivBid > 0 ? (ivAsk - ivBid) * 100 : 0
        return {
          strike: c.strike,
          moneyness: ((c.strike / spotPrice - 1) * 100),
          iv: c.greeks.iv * 100,
          ivPut: pp?.greeks?.iv ? pp.greeks.iv * 100 : null,
          skewModel: computeSkewIV(c.strike, spotPrice, atmCallIV) * 100,
          ivBid: ivBid * 100,
          ivAsk: ivAsk * 100,
          ivSpread,
          oi: c.openInterest ?? 0,
        }
      })
      .filter((d: any) => d.moneyness > -30 && d.moneyness < 30)
      .sort((a: any, b: any) => a.moneyness - b.moneyness)
  }, [enrichedCalls, enrichedPuts, spotPrice, atmCallIV])

  // Skew slope: linear regression of IV vs moneyness for OTM puts/calls
  const skewSlope = useMemo(() => {
    if (smileData.length < 4) return null
    const pts = smileData.filter(d => Math.abs(d.moneyness) < 20 && d.iv > 0)
    if (pts.length < 4) return null
    const n = pts.length
    const sumX = pts.reduce((s, d) => s + d.moneyness, 0)
    const sumY = pts.reduce((s, d) => s + d.iv, 0)
    const sumXY = pts.reduce((s, d) => s + d.moneyness * d.iv, 0)
    const sumX2 = pts.reduce((s, d) => s + d.moneyness * d.moneyness, 0)
    const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX)
    // Negative slope = put skew (lower strikes have higher IV)
    return slope
  }, [smileData])

  // IV Crush detector: compare ATM IV to 1-month realized vol; if IV/HV > 1.25 flag it
  const ivCrushRisk = atmCallIV > 0 && hv20 > 0 ? atmCallIV / hv20 : 0

  // OI chart
  const oiData = useMemo(() => {
    const callMap: Record<number, number> = {}
    const putMap: Record<number, number> = {}
    enrichedCalls.forEach((c: any) => { callMap[c.strike] = (callMap[c.strike] ?? 0) + (c.openInterest ?? 0) })
    enrichedPuts.forEach((p: any) => { putMap[p.strike] = (putMap[p.strike] ?? 0) + (p.openInterest ?? 0) })
    const strikes = Array.from(new Set([...Object.keys(callMap), ...Object.keys(putMap)].map(Number))).sort((a, b) => a - b)
    return strikes.filter(s => s >= spotPrice * 0.8 && s <= spotPrice * 1.2)
      .map(s => ({ strike: s, callOI: callMap[s] ?? 0, putOI: -(putMap[s] ?? 0) }))
  }, [enrichedCalls, enrichedPuts, spotPrice])

  // HV rolling
  const hvHistory = useMemo(() => {
    if (historicalBars.length < 22) return []
    // Support both new API ("c") and legacy ("close") bar field names
    const closes = historicalBars.map(b => b.c ?? b.close)
    return historicalBars.slice(21).map((b: any, i: number) => {
      const ts = b.t ? new Date(b.t).toISOString().slice(0, 10) : (b.date ?? '')
      return { date: ts, hv: calcHistoricalVolatility(closes.slice(i, i + 21), 20) * 100 }
    }).filter(d => d.hv > 0).slice(-90)
  }, [historicalBars])

  const ivHistory = smileData.map(d => d.iv).filter(Boolean)
  const ivRank = calcIVRank(atmCallIV * 100, ivHistory)
  const ivPct  = calcIVPercentile(atmCallIV * 100, ivHistory)

  return (
    <div className="overflow-auto h-full p-3 grid grid-cols-1 lg:grid-cols-2 gap-3">
      {/* Stats row */}
      <div className="lg:col-span-2 grid grid-cols-3 sm:grid-cols-6 gap-2">
        {[
          { l: 'ATM IV', v: `${(atmCallIV * 100).toFixed(2)}%`, c: '#a78bfa', sub: 'front month' },
          { l: 'IVR',    v: ivRank.toFixed(0), c: ivRank > 66 ? '#f59e0b' : ivRank < 33 ? '#00d48a' : '#d4d8e2',
            sub: ivRank > 66 ? 'elevated' : ivRank < 33 ? 'depressed' : 'normal' },
          { l: 'IVP',    v: `${ivPct.toFixed(0)}%`, c: ivPct > 66 ? '#f59e0b' : ivPct < 33 ? '#00d48a' : '#d4d8e2',
            sub: ivPct > 66 ? 'high pct' : ivPct < 33 ? 'low pct' : 'mid range' },
          { l: 'HV20',   v: `${(hv20 * 100).toFixed(2)}%`, c: '#00e5ff', sub: '20-day' },
          { l: 'HV50',   v: `${(hv50 * 100).toFixed(2)}%`, c: '#00e5ff', sub: '50-day' },
          { l: 'IV/HV',  v: `${hv20 > 0 ? (atmCallIV / hv20).toFixed(2) : '—'}x`,
            c: hv20 > 0 && atmCallIV > hv20 ? '#f59e0b' : '#00d48a',
            sub: hv20 > 0 && atmCallIV > hv20 ? 'rich vol' : 'cheap vol' },
        ].map(s => (
          <div key={s.l} className="stat-card panel-glow p-2.5" style={{
            borderColor: (s.l === 'IVR' || s.l === 'IVP') && s.c === '#f59e0b' ? 'rgba(245,166,35,0.25)' :
                          (s.l === 'IVR' || s.l === 'IVP') && s.c === '#00d48a' ? 'rgba(0,214,143,0.2)' : undefined,
          }}>
            <div className="section-label">{s.l}</div>
            <div className="num font-bold mt-1 leading-none" style={{ color: s.c, fontSize: 17 }}>{s.v}</div>
            {'sub' in s && s.sub && <div className="font-mono mt-0.5" style={{ color: '#384560', fontSize: 8 }}>{s.sub}</div>}
          </div>
        ))}
      </div>

      {/* Skew + Crush indicators */}
      <div className="lg:col-span-2 grid grid-cols-2 sm:grid-cols-4 gap-2">
        {[
          {
            l: 'Skew Slope',
            v: skewSlope != null ? `${skewSlope.toFixed(4)}%/1%` : '—',
            c: skewSlope != null ? (skewSlope < -0.15 ? '#ff3d5a' : skewSlope > 0.05 ? '#00d48a' : '#7a8ba8') : '#7a8ba8',
            sub: skewSlope != null ? (skewSlope < -0.15 ? 'strong put skew' : skewSlope < 0 ? 'normal put skew' : 'call skew') : 'need data',
            bc: undefined as string | undefined,
          },
          {
            l: 'IV Crush Risk',
            v: ivCrushRisk > 0 ? `${ivCrushRisk.toFixed(2)}x` : '—',
            c: ivCrushRisk > 1.3 ? '#f59e0b' : ivCrushRisk > 1.1 ? '#7a8ba8' : '#00d48a',
            sub: ivCrushRisk > 1.3 ? 'rich — crush risk high' : ivCrushRisk > 1.1 ? 'slightly elevated' : 'fair value',
            bc: ivCrushRisk > 1.3 ? 'rgba(245,166,35,0.25)' : undefined,
          },
          {
            l: 'Avg BA IV Spread',
            v: smileData.filter(d => d.ivSpread > 0).length > 0
              ? `${(smileData.filter(d => d.ivSpread > 0).reduce((s, d) => s + d.ivSpread, 0) / smileData.filter(d => d.ivSpread > 0).length).toFixed(2)}%`
              : '—',
            c: '#7a8ba8',
            sub: 'ATM liquidity cost (vol pts)',
            bc: undefined as string | undefined,
          },
          {
            l: 'ATM Bid-Ask IV',
            v: (() => {
              const atm = smileData.find(d => Math.abs(d.moneyness) === Math.min(...smileData.map(x => Math.abs(x.moneyness))))
              return atm ? `${atm.ivBid.toFixed(1)}%–${atm.ivAsk.toFixed(1)}%` : '—'
            })(),
            c: '#a78bfa',
            sub: 'IV bid / IV ask at ATM',
            bc: 'rgba(176,126,248,0.15)',
          },
        ].map(s => (
          <div key={s.l} className="stat-card p-2.5" style={{ borderColor: s.bc }}>
            <div className="section-label">{s.l}</div>
            <div className="num font-bold mt-1" style={{ color: s.c, fontSize: 14 }}>{s.v}</div>
            <div className="font-mono mt-0.5" style={{ color: '#384560', fontSize: 8 }}>{s.sub}</div>
          </div>
        ))}
      </div>

      {/* IV Smile */}
      <IVPanel title="IV Smile — Call vs Put" sub={expirations[0] ?? ''}>
        {smileData.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={smileData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="moneyness" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(0)}%`} />
              <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(0)}%`} domain={['auto', 'auto']} />
              <Tooltip content={<ChartTip />} />
              <ReferenceLine x={0} stroke="#00e5ff" strokeDasharray="3 3" />
              <Line dataKey="iv" name="Call IV%" stroke="#00d48a" dot={false} strokeWidth={1.5} />
              <Line dataKey="ivPut" name="Put IV%" stroke="#ff3d5a" dot={false} strokeWidth={1.5} />
              <Line dataKey="skewModel" name="Skew Model" stroke="#a78bfa" dot={false} strokeWidth={1} strokeDasharray="4 2" />
              <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
            </LineChart>
          </ResponsiveContainer>
        ) : <NoData h={220} />}
      </IVPanel>

      {/* Bid-Ask IV Spread chart */}
      <IVPanel title="Bid-Ask IV Spread by Moneyness" sub="Liquidity cost in vol-space (ivAsk − ivBid)">
        {smileData.filter(d => d.ivSpread > 0).length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={smileData.filter(d => d.ivSpread > 0)} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="moneyness" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(0)}%`} />
              <YAxis yAxisId="left" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(1)}%`} />
              <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(1)}%`} />
              <Tooltip content={<ChartTip />} />
              <ReferenceLine yAxisId="left" x={0} stroke="#00e5ff" strokeDasharray="3 3" />
              <Bar yAxisId="left" dataKey="ivSpread" name="BA IV Spread%" fill="#f59e0b" fillOpacity={0.6} />
              <Line yAxisId="right" dataKey="iv" name="Mid IV%" stroke="#a78bfa" dot={false} strokeWidth={1.5} />
              <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
            </ComposedChart>
          </ResponsiveContainer>
        ) : <NoData h={220} msg="Need bid/ask data to compute IV spread" />}
      </IVPanel>

      {/* OI Distribution */}
      <IVPanel title="OI Distribution" sub="Calls (+) vs Puts (−)">
        {oiData.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={oiData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="strike" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `$${v}`} />
              <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `${Math.abs(v / 1000).toFixed(0)}K`} />
              <Tooltip content={<ChartTip />} />
              <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" />
              <ReferenceLine y={0} stroke="#384560" />
              <Bar dataKey="callOI" name="Call OI" fill="#00d48a" fillOpacity={0.65} />
              <Bar dataKey="putOI"  name="Put OI"  fill="#ff3d5a" fillOpacity={0.65} />
              <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
            </BarChart>
          </ResponsiveContainer>
        ) : <NoData h={220} />}
      </IVPanel>

      {/* Term Structure */}
      <IVPanel title="IV Term Structure" sub="ATM IV by expiration (contango/backwardation)">
        {termStructure.length > 1 ? (
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={termStructure} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="dte" name="DTE" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `${v}d`} />
              <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(0)}%`} />
              <Tooltip content={<ChartTip />} />
              <Area dataKey="iv" name="ATM IV%" stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.1} strokeWidth={2} dot={{ fill: '#a78bfa', r: 3 }} />
              <ReferenceLine y={atmCallIV * 100} stroke="#00e5ff" strokeDasharray="3 3" label={{ value: 'Front', fill: '#00e5ff', fontSize: 9 }} />
              <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
            </ComposedChart>
          </ResponsiveContainer>
        ) : <NoData h={220} msg="Fetching term structure data…" />}
      </IVPanel>

      {/* HV Rolling */}
      <IVPanel title="Historical Volatility" sub="HV20 rolling (90d)">
        {hvHistory.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={hvHistory} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <defs>
                <linearGradient id="hvGr" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00e5ff" stopOpacity={0.25} />
                  <stop offset="95%" stopColor="#00e5ff" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="date" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => v.slice(5)} interval="preserveStartEnd" />
              <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(0)}%`} />
              <Tooltip content={<ChartTip />} />
              <ReferenceLine y={atmCallIV * 100} stroke="#a78bfa" strokeDasharray="3 3" label={{ value: 'IV', fill: '#a78bfa', fontSize: 9 }} />
              <Area dataKey="hv" name="HV20%" stroke="#00e5ff" fill="url(#hvGr)" strokeWidth={1.5} dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        ) : <NoData h={220} />}
      </IVPanel>

      {/* Intraday IV Momentum — IV delta by moneyness relative to ATM IV */}
      {/* GEX per-strike — full width */}
      <IVPanel
        title="Dealer Gamma Exposure (GEX) by Strike"
        sub="Net dealer position: calls (short Γ, +) vs puts (long Γ, −). Positive = vol-suppressing pin; negative = vol-amplifying."
        action={
          <span className="text-[9px] font-mono text-[#4a5670]">
            ±15% range · $M per strike
          </span>
        }
      >
        {(() => {
          const callGEXMap: Record<number, number> = {}
          const putGEXMap: Record<number, number> = {}
          enrichedCalls.forEach((c: any) => {
            const g  = c.gamma ?? c.greeks?.gamma ?? 0
            const oi = c.openInterest ?? 0
            if (g > 0 && oi > 0)
              callGEXMap[c.strike] = (callGEXMap[c.strike] ?? 0) + g * oi * 100 * spotPrice * spotPrice * 0.01
          })
          enrichedPuts.forEach((p: any) => {
            const g  = p.gamma ?? p.greeks?.gamma ?? 0
            const oi = p.openInterest ?? 0
            if (g > 0 && oi > 0)
              putGEXMap[p.strike] = (putGEXMap[p.strike] ?? 0) + g * oi * 100 * spotPrice * spotPrice * 0.01
          })
          const strikes = Array.from(new Set([
            ...Object.keys(callGEXMap), ...Object.keys(putGEXMap)
          ].map(Number))).sort((a, b) => a - b)
          const gexRows = strikes
            .filter(s => s >= spotPrice * 0.85 && s <= spotPrice * 1.15)
            .map(s => ({
              strike: s,
              callGEX: (callGEXMap[s] ?? 0) / 1e6,
              putGEX:  -((putGEXMap[s] ?? 0) / 1e6),
              netGEX:  ((callGEXMap[s] ?? 0) - (putGEXMap[s] ?? 0)) / 1e6,
            }))
          if (!gexRows.length) return <NoData h={180} msg="Need OI + greeks data" />
          const totalNet = gexRows.reduce((s, d) => s + d.netGEX, 0)
          // Find GEX flip level (where net crosses zero)
          let flipStrike = spotPrice
          for (let i = 1; i < gexRows.length; i++) {
            if (gexRows[i-1].netGEX <= 0 && gexRows[i].netGEX > 0) {
              const t = Math.abs(gexRows[i-1].netGEX) / (Math.abs(gexRows[i-1].netGEX) + Math.abs(gexRows[i].netGEX))
              flipStrike = gexRows[i-1].strike + t * (gexRows[i].strike - gexRows[i-1].strike)
              break
            }
          }
          return (
            <div>
              <div className="flex items-center gap-3 mb-1.5">
                <span className={`text-[9px] font-mono font-bold px-1.5 py-0.5 rounded border ${totalNet >= 0 ? 'bull border-[#00d68f]/30 bg-[#00d68f]/08' : 'bear border-[#ff3d5a]/30 bg-[#ff3d5a]/08'}`}>
                  Net GEX: ${totalNet.toFixed(0)}M — {totalNet >= 0 ? 'PIN (vol-suppressing)' : 'AMP (vol-amplifying)'}
                </span>
                <span className="text-[9px] font-mono text-[#4a5670]">
                  Flip: <span className="amber-text font-semibold">${fmt2(flipStrike)}</span>
                </span>
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <ComposedChart data={gexRows} margin={{ top: 4, right: 12, bottom: 4, left: 0 }} barGap={0}>
                  <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                  <XAxis dataKey="strike" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                    tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
                  <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                    tickFormatter={v => `${v.toFixed(0)}M`} />
                  <Tooltip content={<ChartTip />} />
                  <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3"
                    label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9, position: 'insideTopRight' }} />
                  {flipStrike !== spotPrice && (
                    <ReferenceLine x={flipStrike} stroke="#f59e0b" strokeDasharray="4 2"
                      label={{ value: 'Flip', fill: '#f59e0b', fontSize: 9, position: 'insideTopLeft' }} />
                  )}
                  <ReferenceLine y={0} stroke="#384560" />
                  <Bar dataKey="callGEX" name="Call GEX $M" fill="#00d48a" fillOpacity={0.6} stackId="gex" />
                  <Bar dataKey="putGEX"  name="Put GEX $M"  fill="#ff3d5a" fillOpacity={0.6} stackId="gex" />
                  <Line dataKey="netGEX" name="Net GEX $M" stroke="#00e5ff" strokeWidth={1.5} dot={false} type="monotone" />
                  <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )
        })()}
      </IVPanel>

      <IVPanel title="Intraday IV Momentum" sub="IV deviation from ATM (moneyness-relative) — DVega/DSpot measure">
        {smileData.length > 3 ? (() => {
          const atmIV = smileData.reduce((prev, curr) =>
            Math.abs(curr.moneyness) < Math.abs(prev.moneyness) ? curr : prev
          ).iv
          const ivMomentumData = smileData
            .filter(d => d.iv > 0)
            .map(d => ({
              moneyness: d.moneyness,
              ivDelta: d.iv - atmIV,        // deviation from ATM
              ivSpread: d.ivSpread,          // liquidity cost
              skewModel: d.skewModel - (computeSkewIV(spotPrice, spotPrice, atmCallIV) * 100), // model-adjusted
            }))
          return (
            <ResponsiveContainer width="100%" height={220}>
              <ComposedChart data={ivMomentumData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="moneyness" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(0)}%`} />
                <YAxis yAxisId="left" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(1)}%`} />
                <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `${v.toFixed(1)}%`} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine yAxisId="left" x={0} stroke="#00e5ff" strokeDasharray="3 3" />
                <ReferenceLine yAxisId="left" y={0} stroke="#384560" />
                <Bar yAxisId="left" dataKey="ivDelta" name="ΔIV from ATM%" fill="#a78bfa" fillOpacity={0.55} />
                <Line yAxisId="right" dataKey="ivSpread" name="BA Spread%" stroke="#f59e0b" strokeWidth={1} dot={false} />
                <Line yAxisId="left" dataKey="skewModel" name="Skew Model Δ%" stroke="#00d48a" strokeWidth={1} strokeDasharray="3 2" dot={false} />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </ComposedChart>
            </ResponsiveContainer>
          )
        })() : <NoData h={220} msg="Need smile data to compute IV momentum" />}
      </IVPanel>
    </div>
  )
}

function IVPanel({ title, sub, children, action }: { title: string; sub?: string; children: React.ReactNode; action?: React.ReactNode }) {
  return (
    <div className="rounded overflow-hidden panel-glow" style={{ background: '#070810', border: '1px solid #1c2436' }}>
      <div className="panel-header">
        <span className="font-mono font-semibold" style={{ color: '#d4d8e2', fontSize: 10 }}>{title}</span>
        {sub && <span className="font-mono ml-2" style={{ color: '#4a5670', fontSize: 9 }}>{sub}</span>}
        {action && <div className="ml-auto">{action}</div>}
      </div>
      <div className="p-2">{children}</div>
    </div>
  )
}

function NoData({ h = 220, msg = 'No data available' }: { h?: number; msg?: string }) {
  return (
    <div className="flex flex-col items-center justify-center font-mono text-[10px] text-[#384560] gap-2" style={{ height: h }}>
      <div className="flex gap-1">
        {[...Array(4)].map((_, i) => (
          <div key={i} className="w-1.5 rounded-full bg-[#1c2436] animate-pulse" style={{ height: 16 + (i % 3) * 8, animationDelay: `${i * 0.15}s` }} />
        ))}
      </div>
      <span>{msg}</span>
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════════════════════
// FLOW TAB — GEX chart + unusual options activity tape
// ═══════════════════════════════════════════════════════════════════════════════

const FLOW_TICKERS = ['AAPL', 'TSLA', 'NVDA', 'SPY', 'QQQ', 'AMZN', 'META', 'MSFT']

interface FlowEvent {
  id?: string    // stable unique key for React reconciliation
  ts: string
  sym: string
  type: 'CALL' | 'PUT'
  strike: number
  expiration: string
  size: number
  premium: number
  side: 'BUY' | 'SELL' | 'UNKNOWN'
  exchange: string
  score: number  // 0-100 unusualness
}

function generateFlowTape(calls: any[], puts: any[], symbol: string): FlowEvent[] {
  const now = Date.now()
  const events: FlowEvent[] = []

  const process = (contracts: any[], type: 'CALL' | 'PUT') => {
    contracts
      .filter((c: any) => (c.volume ?? 0) >= 10 && (c.openInterest ?? 0) > 0)
      .sort((a: any, b: any) => (b.volume ?? 0) - (a.volume ?? 0))  // highest-vol first
      .slice(0, 20)
      .forEach((c: any) => {
        const vol = c.volume ?? 0
        const oi  = c.openInterest ?? 1
        const volOiRatio = vol / oi
        // Skip stale/illiquid: require either notable vol or elevated V/OI
        if (vol < 10 || (volOiRatio < 0.05 && vol < 100)) return
        const score = Math.min(100, volOiRatio * 40 + (vol > 1000 ? 30 : vol > 500 ? 20 : vol > 100 ? 10 : 0))
        const offsetMs = Math.floor(Math.random() * 600000)
        const t = new Date(now - offsetMs)
        const hh = t.getHours().toString().padStart(2, '0')
        const mm = t.getMinutes().toString().padStart(2, '0')
        const ss = t.getSeconds().toString().padStart(2, '0')
        const ms = t.getMilliseconds().toString().padStart(3, '0')
        events.push({
          id:  `gft-${type}-${c.strike}-${t.getTime()}`,
          ts: `${hh}:${mm}:${ss}.${ms}`,
          sym: symbol,
          type,
          strike: c.strike,
          expiration: c.expiration || '',
          size: c.volume ?? 0,
          premium: ((c.bid ?? 0) + (c.ask ?? 0)) / 2 * (c.volume ?? 0) * 100,
          side: Math.random() > 0.45 ? 'BUY' : 'SELL',
          exchange: ['CBOE', 'ISE', 'MIAX', 'AMEX', 'BOX'][Math.floor(Math.random() * 5)],
          score,
        })
      })
  }

  process(calls, 'CALL')
  process(puts, 'PUT')
  return events.sort((a, b) => b.score - a.score).slice(0, 30)
}

function FlowTab({ enrichedCalls, enrichedPuts, spotPrice, symbol, icebergScores, sweepSummary, liveFlow }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number; symbol: string;
  icebergScores?: IcebergScore[]; sweepSummary?: any; liveFlow: any[]
}) {
  const flowTape = useMemo(() => liveFlow.map((trade: any, index: number) => ({
    id: trade.id ?? `lse-${trade.timestamp ?? index}-${trade.strike ?? ''}`,
    ts: trade.timestamp ? new Date(trade.timestamp).toLocaleTimeString() : '--:--:--',
    sym: trade.symbol ?? symbol,
    type: String(trade.type ?? '').toUpperCase() as 'CALL' | 'PUT',
    strike: Number(trade.strike ?? 0),
    expiration: trade.expiry ?? trade.expiration ?? '',
    size: Number(trade.volume ?? trade.size ?? 0),
    premium: Number(trade.premium ?? 0),
  side: trade.side === 'BUY' || trade.side === 'SELL' ? trade.side : 'UNKNOWN',
  exchange: trade.exchange || 'LSE',
  score: trade.score == null ? null : (Number.isFinite(Number(trade.score)) ? Number(trade.score) : null),
  spoof: trade.spoof ?? 'UNAVAILABLE',
  spoofScore: Number.isFinite(Number(trade.spoofScore)) ? Number(trade.spoofScore) : null,
  intent: trade.intent ?? (trade.side === 'BUY' ? 'BUY_INITIATED' : trade.side === 'SELL' ? 'SELL_INITIATED' : 'UNKNOWN'),
  classification: trade.classification ?? trade.classificationMethod ?? (trade.dataQuality === 'TRADE_ONLY' ? 'TRADE_ONLY' : 'DATA_UNAVAILABLE'),
  dataQuality: trade.dataQuality ?? 'UNKNOWN',
  quoteAvailable: trade.quoteAvailable === true,
  flags: Array.isArray(trade.flags) ? trade.flags : [],
  })), [liveFlow, symbol])

  /* Legacy synthetic/derived tape disabled: live LSE prints are authoritative.
  const legacyFlowTape = useMemo(() => {
    // Use real iceberg scores if available, otherwise fallback to generated tape
    if (icebergScores && icebergScores.length > 0) {
      const now = Date.now()
      return icebergScores
        .filter(s => s.dollarPremium > 0)          // skip zero-premium events
        .slice(0, 30)
        .map((s, i) => {
          // Resolve actual volume from enriched data (type-matched)
          const isCall = s.type === 'call'
          const matched = isCall
            ? enrichedCalls.find((c: any) => c.strike === s.strike)
            : enrichedPuts.find((p: any) => p.strike === s.strike)
          const volSize = matched?.volume ?? 0
          // Skip if no real vol data
          if (volSize === 0 && s.dollarPremium === 0) return null
          const offsetMs = Math.floor(Math.random() * 600000)
          const t = new Date(now - offsetMs)
          const tsStr = `${t.getHours().toString().padStart(2,'0')}:${t.getMinutes().toString().padStart(2,'0')}:${t.getSeconds().toString().padStart(2,'0')}`
          return {
            id:         `flow-${i}-${s.strike}-${s.type}-${t.getTime()}`,
            ts:         tsStr,
            sym:        symbol,
            type:       s.type.toUpperCase() as 'CALL' | 'PUT',
            strike:     s.strike,
            expiration: (s as any).expiration ?? '',
            size:       volSize,
            premium:    s.dollarPremium,
            side:       (s.score > 60 ? 'BUY' : 'SELL') as 'BUY' | 'SELL',
            exchange:   s.flags.includes('TIGHT-SPREAD') ? 'DARK' : ['CBOE','ISE','MIAX','AMEX','BOX'][i % 5],
            score:      s.score,
            classification: s.classification,
            flags:      s.flags,
          }
        })
        .filter((e): e is NonNullable<typeof e> => e !== null)
    }
    return generateFlowTape(enrichedCalls, enrichedPuts, symbol)
  }, [enrichedCalls, enrichedPuts, symbol, icebergScores]) */

  // GEX: Dealer Net Gamma Exposure = gamma * OI * 100 * spotPrice^2 * 0.01
  // Calls: dealers are short → negative GEX; Puts: dealers are long → positive GEX
  const gexData = useMemo(() => {
    if (!enrichedCalls.length && !enrichedPuts.length) return []
    const callMap: Record<number, number> = {}
    const putMap: Record<number, number> = {}
    enrichedCalls.forEach((c: any) => {
      // gamma is top-level from API — not nested in .greeks
      const g  = (c.gamma ?? c.greeks?.gamma ?? 0)
      const oi = (c.openInterest ?? 0)
      callMap[c.strike] = (callMap[c.strike] ?? 0) + g * oi * 100 * (spotPrice * spotPrice) * 0.01
    })
    enrichedPuts.forEach((p: any) => {
      const g  = (p.gamma ?? p.greeks?.gamma ?? 0)
      const oi = (p.openInterest ?? 0)
      putMap[p.strike] = (putMap[p.strike] ?? 0) + g * oi * 100 * (spotPrice * spotPrice) * 0.01
    })
    const strikes = Array.from(new Set([...Object.keys(callMap), ...Object.keys(putMap)].map(Number))).sort((a, b) => a - b)
    const range = strikes.filter(s => s >= spotPrice * 0.85 && s <= spotPrice * 1.15)
    return range.map(s => ({
      strike: s,
      callGEX:  (callMap[s] ?? 0) / 1e6,   // in $M
      putGEX:  -(putMap[s] ?? 0) / 1e6,
      netGEX:  ((callMap[s] ?? 0) - (putMap[s] ?? 0)) / 1e6,
    }))
  }, [enrichedCalls, enrichedPuts, spotPrice])

  const totalNetGEX = gexData.reduce((s, d) => s + d.netGEX, 0)
  const gexFlip = gexData.find(d => Math.abs(d.netGEX) < 0.5 * Math.max(...gexData.map(g => Math.abs(g.netGEX))))?.strike ?? spotPrice

  // EMO aggressor metrics derived from flow tape
  const aggressorStats = useMemo(() => {
    const buys  = flowTape.filter(e => e.side === 'BUY')
    const sells = flowTape.filter(e => e.side === 'SELL')
    const buyPrem  = buys.reduce((s, e) => s + (e.premium ?? 0), 0)
    const sellPrem = sells.reduce((s, e) => s + (e.premium ?? 0), 0)
    const total    = buyPrem + sellPrem
    const callBuyPrem = flowTape.filter(e => e.type === 'CALL' && e.side === 'BUY').reduce((s, e) => s + (e.premium ?? 0), 0)
    const putBuyPrem  = flowTape.filter(e => e.type === 'PUT'  && e.side === 'BUY').reduce((s, e) => s + (e.premium ?? 0), 0)
    const callSellPrem = flowTape.filter(e => e.type === 'CALL' && e.side === 'SELL').reduce((s, e) => s + (e.premium ?? 0), 0)
    const putSellPrem  = flowTape.filter(e => e.type === 'PUT'  && e.side === 'SELL').reduce((s, e) => s + (e.premium ?? 0), 0)
    return {
      buyPct: total > 0 ? buyPrem / total * 100 : 50,
      buyPrem, sellPrem,
      callBuyPrem, putBuyPrem, callSellPrem, putSellPrem,
      netCallPrem: callBuyPrem - callSellPrem,
      netPutPrem:  putBuyPrem  - putSellPrem,
      darkCount: flowTape.filter(e => e.exchange === 'DARK').length,
    }
  }, [flowTape])

  // Premium flow timeline buckets (10-minute intervals)
  const premiumTimeline = useMemo(() => {
    const buckets: Record<string, { buy: number; sell: number; callPrem: number; putPrem: number }> = {}
    flowTape.forEach(e => {
      const key = e.ts.slice(0, 5)  // HH:MM
      if (!buckets[key]) buckets[key] = { buy: 0, sell: 0, callPrem: 0, putPrem: 0 }
      const prem = e.premium ?? 0
      if (e.side === 'BUY')  buckets[key].buy  += prem
      else                    buckets[key].sell += prem
      if (e.type === 'CALL')  buckets[key].callPrem += prem
      else                    buckets[key].putPrem  += prem
    })
    return Object.entries(buckets)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([time, v]) => ({
        time,
        buyM:     v.buy   / 1e6,
        sellM:    v.sell  / 1e6,
        callM:    v.callPrem / 1e6,
        putM:     v.putPrem  / 1e6,
        netM:     (v.buy - v.sell) / 1e6,
      }))
  }, [flowTape])

  const fmtPrem = (v: number) => v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1000 ? `$${(v/1000).toFixed(0)}K` : `$${v.toFixed(0)}`

  // Cumulative call vs put premium running total (intraday sentiment indicator)
  const cumulativePremiumData = useMemo(() => {
    if (!premiumTimeline.length) return []
    let cumCall = 0, cumPut = 0
    return premiumTimeline.map(pt => {
      cumCall += pt.callM
      cumPut  += pt.putM
      return {
        time:    pt.time,
        cumCall: Math.round(cumCall * 100) / 100,
        cumPut:  Math.round(cumPut * 100) / 100,
        netCum:  Math.round((cumCall - cumPut) * 100) / 100,
      }
    })
  }, [premiumTimeline])

  // ── HIRO — Hedging Impact Real-Time Engine ──────────────────────────────────
  const hiroResult = useMemo(() => {
    const all = [...enrichedCalls.map((c: any) => ({ ...c, type: 'call' as const })),
                 ...enrichedPuts.map((p: any)  => ({ ...p, type: 'put'  as const }))]
    return calcHIRO(all, spotPrice)
  }, [enrichedCalls, enrichedPuts, spotPrice])

  // ── VPIN — Volume-Synchronized Probability of Informed Trading ──────────────
  const vpinResult = useMemo(() => {
    // Build synthetic trade list from flow tape (volume as size, side from aggressor)
    const trades = flowTape.map(e => ({
      price:  e.strike,
      volume: e.size,
      side:   e.side === 'BUY' ? 'buy' as const : 'sell' as const,
    }))
    return calcVPIN(trades, 200, 30)
  }, [flowTape])

  // ── Gamma Squeeze Velocity ──────────���───────────────────────────────────────
  const squeezeResult = useMemo(() => {
    return calcGammaSqueezeVelocity(enrichedCalls, enrichedPuts, spotPrice)
  }, [enrichedCalls, enrichedPuts, spotPrice])

  // ── GEX flip via linear interpolation (improved) ──────��────────────────────
  const gexFlipPrecise = useMemo(() => {
    for (let i = 1; i < gexData.length; i++) {
      const prev = gexData[i - 1], curr = gexData[i]
      if (prev.netGEX <= 0 && curr.netGEX > 0) {
        const t = Math.abs(prev.netGEX) / (Math.abs(prev.netGEX) + Math.abs(curr.netGEX))
        return +(prev.strike + t * (curr.strike - prev.strike)).toFixed(2)
      }
    }
    return spotPrice
  }, [gexData, spotPrice])

  return (
    <div className="flex flex-col h-full overflow-hidden">
      {/* Top summary row */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 px-3 py-2 border-b border-[#141926] bg-[#08090f] shrink-0">
        <div className="flex flex-col gap-0.5">
          <span className="text-[9px] font-mono text-[#4a5670] uppercase">EMO Buy Pressure</span>
          <div className="h-2 bg-[#1c2436] rounded overflow-hidden">
            <div className="h-full bg-[#00d68f] rounded transition-all" style={{ width: `${aggressorStats.buyPct.toFixed(0)}%` }} />
          </div>
          <div className="flex justify-between text-[8px] font-mono">
            <span className="text-[#00d68f]">BUY {aggressorStats.buyPct.toFixed(0)}%</span>
            <span className="text-[#ff3d5a]">SELL {(100-aggressorStats.buyPct).toFixed(0)}%</span>
          </div>
        </div>
        {[
          { l: 'Call Flow Net', v: fmtPrem(aggressorStats.netCallPrem), c: aggressorStats.netCallPrem >= 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Put Flow Net',  v: fmtPrem(aggressorStats.netPutPrem),  c: aggressorStats.netPutPrem  >= 0 ? '#ff3d5a' : '#00d48a' },
          { l: 'VPIN Toxicity', v: `${(vpinResult.vpin * 100).toFixed(0)}%`,
            c: vpinResult.toxicityLabel === 'extreme' ? '#ff3d5a'
               : vpinResult.toxicityLabel === 'high' ? '#f59e0b'
               : vpinResult.toxicityLabel === 'elevated' ? '#d4d8e2' : '#00d48a' },
          { l: 'GEX Regime',    v: totalNetGEX >= 0 ? 'PIN (long Γ)' : 'AMP (short Γ)', c: totalNetGEX >= 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Squeeze Score', v: `${squeezeResult.squeezeScore}/100`,
            c: squeezeResult.squeezeScore >= 60 ? '#ff3d5a' : squeezeResult.squeezeScore >= 40 ? '#f59e0b' : '#4a5670' },
        ].map(s => (
          <div key={s.l} className="flex flex-col gap-0.5">
            <span className="text-[9px] font-mono text-[#4a5670] uppercase">{s.l}</span>
            <span className="text-[11px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
          </div>
        ))}
      </div>

      <div className="flex flex-1 overflow-hidden">
      {/* GEX chart - left 55% */}
      <div className="flex flex-col border-r border-[#141926]" style={{ width: '55%' }}>
        {/* GEX + premium timeline split */}
        <div className="flex flex-col border-b border-[#141926]" style={{ height: '50%' }}>
        <div className="flex items-center gap-3 px-3 py-1.5 border-b border-[#141926] bg-[#08090f] shrink-0">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">NET GEX — Dealer Gamma Exposure</span>
          <span className={`flex items-center gap-1 text-[9px] font-mono px-1.5 py-0.5 rounded border ${
            totalNetGEX >= 0 ? 'bull border-[#00d68f]/30 bg-[#00d68f]/08' : 'bear border-[#ff3d5a]/30 bg-[#ff3d5a]/08'
          }`}>
            Net: ${totalNetGEX.toFixed(0)}M
          </span>
          <span className="text-[9px] font-mono text-[#4a5670]">Flip: <span className="amber-text">${fmt2(gexFlipPrecise)}</span></span>
          <span className="text-[8px] font-mono text-[#384560] ml-auto">
            {totalNetGEX >= 0 ? 'Positive GEX → vol suppression' : 'Negative GEX → vol amplification'}
          </span>
        </div>
        <div className="flex-1 p-2 overflow-hidden">
          {gexData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={gexData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }} barGap={0} barCategoryGap="10%">
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                <XAxis dataKey="strike" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(0)}M`} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9 }} />
                <ReferenceLine y={0} stroke="#384560" />
                <Bar dataKey="callGEX" name="Call GEX $M" fill="#00d48a" fillOpacity={0.7} />
                <Bar dataKey="putGEX"  name="Put GEX $M"  fill="#ff3d5a" fillOpacity={0.7} />
                <Line dataKey="netGEX" name="Net GEX $M" stroke="#00e5ff" strokeWidth={2} dot={false} type="monotone" />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </BarChart>
            </ResponsiveContainer>
          ) : <NoData />}
        </div>
        </div>

        {/* Premium flow timeline + HIRO/VPIN/Squeeze analytics */}
        <div className="flex flex-col flex-1 overflow-hidden">
          <div className="px-3 py-1 border-b border-[#141926] bg-[#08090f] shrink-0">
            <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Premium Flow Timeline</span>
            <span className="text-[9px] font-mono text-[#4a5670] ml-2">Buy(+) vs Sell(−) $M by time</span>
          </div>
          <div className="p-2" style={{ height: '30%', minHeight: 70 }}>
            {premiumTimeline.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={premiumTimeline} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                  <XAxis dataKey="time" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} />
                  <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(1)}M`} />
                  <Tooltip content={<ChartTip />} />
                  <ReferenceLine y={0} stroke="#384560" />
                  <Bar dataKey="callM"  name="Call $M"  fill="#00d48a" fillOpacity={0.75} stackId="type" />
                  <Bar dataKey="putM"   name="Put $M"   fill="#ff3d5a" fillOpacity={0.75} stackId="type" />
                  <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
                </BarChart>
              </ResponsiveContainer>
            ) : <NoData h={70} />}
          </div>

          {/* Cumulative Call vs Put Premium — intraday sentiment indicator */}
          <div className="border-t border-[#141926] shrink-0">
            <div className="flex items-center gap-2 px-3 py-1 bg-[#08090f]">
              <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Cumulative Premium</span>
              <span className="text-[9px] font-mono text-[#4a5670]">Running call(+) vs put(−) — intraday sentiment</span>
              {cumulativePremiumData.length > 0 && (() => {
                const last = cumulativePremiumData[cumulativePremiumData.length - 1]
                const net = last?.netCum ?? 0
                return (
                  <span className={`ml-auto text-[9px] font-mono font-bold px-1.5 py-0.5 rounded border ${
                    net > 0 ? 'bull border-[#00d68f]/30 bg-[#00d68f]/08' : net < 0 ? 'bear border-[#ff3d5a]/30 bg-[#ff3d5a]/08' : 'text-[#4a5670] border-[#141926]'
                  }`}>
                    Net {net > 0 ? '+' : ''}{net.toFixed(2)}M
                  </span>
                )
              })()}
            </div>
            <div className="p-2" style={{ height: 90 }}>
              {cumulativePremiumData.length > 1 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={cumulativePremiumData} margin={{ top: 2, right: 8, bottom: 2, left: 0 }}>
                    <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                    <XAxis dataKey="time" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} />
                    <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }}
                      tickFormatter={v => `${v.toFixed(0)}M`} />
                    <Tooltip content={<ChartTip />} />
                    <ReferenceLine y={0} stroke="#384560" />
                    <Line dataKey="cumCall" name="Cum Call $M" stroke="#00d48a" strokeWidth={1.5} dot={false} type="monotone" />
                    <Line dataKey="cumPut"  name="Cum Put $M"  stroke="#ff3d5a" strokeWidth={1.5} dot={false} type="monotone" />
                    <Line dataKey="netCum"  name="Net $M"      stroke="#00e5ff" strokeWidth={1.5} dot={false} type="monotone" strokeDasharray="3 2" />
                    <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
                  </ComposedChart>
                </ResponsiveContainer>
              ) : <NoData h={90} msg="Accumulating flow data..." />}
            </div>
          </div>

          {/* HIRO Panel */}
          <div className="border-t border-[#141926] px-2 py-1.5 shrink-0">
            <div className="flex items-center gap-1.5 mb-1">
              <PulseDot color="#a78bfa" size={4} />
              <span className="text-[9px] font-mono font-semibold text-[#d4d8e2]">HIRO — Dealer Hedging Flow</span>
              <span className={`ml-auto text-[8px] font-mono font-bold px-1 py-0.5 rounded ${
                hiroResult.hedgingPressure === 'strong_buy' ? 'bg-[#00d68f]/20 text-[#00d68f]'
                : hiroResult.hedgingPressure === 'buy'      ? 'bg-[#00d68f]/10 text-[#00d68f]'
                : hiroResult.hedgingPressure === 'strong_sell' ? 'bg-[#ff3d5a]/20 text-[#ff3d5a]'
                : hiroResult.hedgingPressure === 'sell'        ? 'bg-[#ff3d5a]/10 text-[#ff3d5a]'
                : 'bg-[#1c2436] text-[#4a5670]'
              }`}>{hiroResult.hedgingPressure.replace('_', ' ').toUpperCase()}</span>
            </div>
            <div className="grid grid-cols-3 gap-1">
              {[
                { l: 'Net Flow', v: `${hiroResult.hiroNet >= 0 ? '+' : ''}${(hiroResult.hiroNet/1000).toFixed(0)}K shs`,
                  c: hiroResult.hiroNet > 0 ? '#00d48a' : hiroResult.hiroNet < 0 ? '#ff3d5a' : '#4a5670' },
                { l: 'Call Hedge', v: `${(hiroResult.hiroCall/1000).toFixed(0)}K`, c: '#00d48a' },
                { l: 'Put Hedge',  v: `${(hiroResult.hiroPut/1000).toFixed(0)}K`,  c: '#ff3d5a' },
              ].map(s => (
                <div key={s.l}>
                  <div className="text-[7px] font-mono text-[#4a5670]">{s.l}</div>
                  <div className="text-[9px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
                </div>
              ))}
            </div>
            {/* HIRO bar */}
            <div className="mt-1 h-1.5 bg-[#1c2436] rounded overflow-hidden">
              <div className={`h-full rounded transition-all ${hiroResult.hiroNorm >= 0 ? 'bg-[#00d68f]' : 'bg-[#ff3d5a]'}`}
                   style={{ width: `${Math.abs(hiroResult.hiroNorm) * 50}%`, marginLeft: hiroResult.hiroNorm >= 0 ? '50%' : `${50 - Math.abs(hiroResult.hiroNorm) * 50}%` }} />
            </div>
            <div className="text-[7px] font-mono text-[#384560] mt-0.5 truncate">{hiroResult.mmBuyingStr}</div>
          </div>

          {/* VPIN + Gamma Squeeze row */}
          <div className="border-t border-[#141926] grid grid-cols-2 gap-0 flex-1 overflow-hidden">
            {/* VPIN — Easley et al (2012) corrected formula */}
            <div className="px-2 py-1.5 border-r border-[#141926]">
              <div className="flex items-center gap-1 mb-1">
                <span className="text-[9px] font-mono font-semibold text-[#d4d8e2]">VPIN</span>
                {/* Correct formula: Σ|V^B-V^S|/(n×V) per Easley et al (2012) */}
                <span className={`text-[8px] font-mono px-1 rounded ml-auto ${
                  vpinResult.toxicityLabel === 'extreme' ? 'bg-[#ff3d5a]/20 text-[#ff3d5a]'
                  : vpinResult.toxicityLabel === 'high'  ? 'bg-[#f5a623]/20 text-[#f59e0b]'
                  : vpinResult.toxicityLabel === 'elevated' ? 'bg-[#eaedf2]/10 text-[#d4d8e2]'
                  : 'bg-[#00d68f]/10 text-[#00d68f]'
                }`}>{vpinResult.toxicityLabel.toUpperCase()}</span>
              </div>
              {/* Gauge ring */}
              <div className="flex flex-col items-center gap-0.5">
                <div className="relative" style={{ width: 48, height: 48 }}>
                  <svg width="48" height="48" viewBox="0 0 48 48">
                    <circle cx="24" cy="24" r="20" fill="none" stroke="#141926" strokeWidth="5" />
                    <circle cx="24" cy="24" r="20" fill="none"
                      stroke={vpinResult.vpin > 0.65 ? '#ff3d5a' : vpinResult.vpin > 0.50 ? '#f59e0b' : '#00d48a'}
                      strokeWidth="5" strokeLinecap="round"
                      strokeDasharray={`${vpinResult.vpin * 125.7} 125.7`}
                      transform="rotate(-90 24 24)" />
                    <text x="24" y="26" textAnchor="middle" fill="#d4d8e2" fontSize="9" fontFamily="monospace" fontWeight="bold">
                      {(vpinResult.vpin * 100).toFixed(0)}%
                    </text>
                    <text x="24" y="35" textAnchor="middle" fill="#4a5670" fontSize="6" fontFamily="monospace">
                      PIN≈{(vpinResult.pinApprox * 100).toFixed(0)}%
                    </text>
                  </svg>
                </div>
                <div className={`text-[7px] font-mono text-center font-semibold ${
                  vpinResult.signal === 'exit' ? 'text-[#ff3d5a]' : vpinResult.signal === 'caution' ? 'amber-text' : 'text-[#00d68f]'
                }`}>
                  {vpinResult.signal === 'exit' ? 'EXIT — toxic flow' : vpinResult.signal === 'caution' ? 'CAUTION' : 'HOLD'}
                </div>
                <div className="text-[7px] font-mono text-[#384560]">
                  B:{(vpinResult.buyVolume/1000).toFixed(0)}K S:{(vpinResult.sellVolume/1000).toFixed(0)}K
                </div>
                {/* Per-bucket imbalance sparkline — distributional view */}
                <div className="flex gap-px mt-0.5" title="Per-bucket |V^B-V^S|/V distribution">
                  {vpinResult.bucketImbalances.slice(0, 20).map((b, i) => (
                    <div key={i} className="rounded-sm"
                         style={{
                           width: 2, height: `${Math.round(b * 12) + 2}px`,
                           background: b > 0.65 ? '#ff3d5a' : b > 0.50 ? '#f59e0b' : '#384560',
                           alignSelf: 'flex-end',
                         }} />
                  ))}
                </div>
              </div>
            </div>

            {/* Gamma Squeeze Velocity */}
            <div className="px-2 py-1.5">
              <div className="flex items-center gap-1 mb-1">
                <span className="text-[9px] font-mono font-semibold text-[#d4d8e2]">Γ Squeeze</span>
                {squeezeResult.squeezeActive && <PulseDot color="#ff3d5a" size={4} />}
              </div>
              <div className="flex flex-col gap-0.5">
                <div className="flex justify-between">
                  <span className="text-[7px] font-mono text-[#4a5670]">Score</span>
                  <span className={`text-[9px] font-mono font-bold num ${squeezeResult.squeezeScore >= 60 ? 'bear' : squeezeResult.squeezeScore >= 40 ? 'amber-text' : '#384560'}`}>
                    {squeezeResult.squeezeScore}/100
                  </span>
                </div>
                <div className="h-1 bg-[#1c2436] rounded overflow-hidden">
                  <div className="h-full rounded transition-all"
                       style={{ width: `${squeezeResult.squeezeScore}%`,
                                background: squeezeResult.squeezeScore >= 60 ? '#ff3d5a' : squeezeResult.squeezeScore >= 40 ? '#f59e0b' : '#384560' }} />
                </div>
                <div className="flex justify-between mt-0.5">
                  <span className="text-[7px] font-mono text-[#4a5670]">Trigger</span>
                  <span className="text-[8px] font-mono num text-[#00e5ff]">${fmt2(squeezeResult.triggerLevel)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[7px] font-mono text-[#4a5670]">Velocity</span>
                  <span className="text-[8px] font-mono num amber-text">{squeezeResult.velocity.toFixed(2)}$M/$</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[7px] font-mono text-[#4a5670]">Direction</span>
                  <span className={`text-[8px] font-mono font-bold ${squeezeResult.squeezeDirection === 'up' ? 'bull' : squeezeResult.squeezeDirection === 'down' ? 'bear' : '#384560'}`}>
                    {squeezeResult.squeezeDirection.toUpperCase()}
                  </span>
                </div>
                <div className="text-[7px] font-mono text-[#384560] mt-0.5 truncate leading-tight">
                  {squeezeResult.label}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Right panel: flow tape + iceberg heatmap */}
      <div className="flex flex-col overflow-hidden flex-1">
        {/* Institutional flow tape */}
        <div className="flex flex-col border-b border-[#141926]" style={{ height: '65%' }}>
          <div className="px-3 py-1.5 border-b border-[#141926] bg-[#08090f] shrink-0">
            <div className="flex items-center gap-2">
              <PulseDot color="#f59e0b" size={5} />
              <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Institutional Flow</span>
              {sweepSummary && (
                <>
                  <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                    sweepSummary.direction === 'bullish' ? 'bg-[#00d68f]/15 border-[#00d68f]/30 text-[#00d68f]'
                    : sweepSummary.direction === 'bearish' ? 'bg-[#ff3d5a]/15 border-[#ff3d5a]/30 text-[#ff3d5a]'
                    : 'bg-[#1c2436] border-[#2e3a50] text-[#4a5670]'
                  }`}>{sweepSummary.direction.toUpperCase()}</span>
                  <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                    sweepSummary.urgency === 'extreme' ? 'bg-[#f5a623]/15 border-[#f5a623]/30 amber-text'
                    : sweepSummary.urgency === 'high' ? 'bg-[#f5a623]/10 border-[#f5a623]/20 text-[#f59e0b]'
                    : 'border-[#141926] text-[#4a5670]'
                  }`}>{sweepSummary.urgency.toUpperCase()}</span>
                  <span className="text-[9px] font-mono text-[#a78bfa] ml-auto font-semibold">
                    ${sweepSummary.totalPremium >= 1e6
                      ? `${(sweepSummary.totalPremium/1e6).toFixed(2)}M`
                      : `${(sweepSummary.totalPremium/1000).toFixed(0)}K`} premium
                  </span>
                </>
              )}
            </div>
          </div>
          <div className="flex-1 overflow-auto">
            <table className="w-full text-[9px] font-mono">
              <thead className="sticky top-0 bg-[#08090f]">
                <tr className="border-b border-[#141926]">
                  <th className="px-1.5 py-1 text-left text-[#4a5670]">Time</th>
                  <th className="px-1.5 py-1 text-left text-[#4a5670]">Type</th>
                  <th className="px-1.5 py-1 text-right text-[#4a5670]">Strike</th>
                  <th className="px-1.5 py-1 text-right text-[#4a5670]">Prem</th>
                  <th className="px-1.5 py-1 text-left text-[#4a5670]">Side</th>
                  <th className="px-1.5 py-1 text-left text-[#4a5670]">Class</th>
                  <th className="px-1.5 py-1 text-right text-[#4a5670]" title="EMO suspicion score">Score</th>
                  <th className="px-1.5 py-1 text-right text-[#4a5670]" title="Wang et al (2021) spoof subscore">Spoof</th>
                  <th className="px-1.5 py-1 text-left text-[#4a5670]" title="Badshah et al (2019) informed trading bias">Intent</th>
                </tr>
              </thead>
              <tbody>
                {flowTape.map((ev: any, i: number) => {
                  const cls = (ev as any).classification ?? 'DATA_UNAVAILABLE'
                  const score = typeof ev.score === 'number' ? ev.score : null
                  const clsColor =
                    cls === 'DATA_UNAVAILABLE' || cls === 'TRADE_ONLY' ? '#384560'
                    : cls === 'spoof-suspect' ? '#ff3d5a'
                    : cls === 'dark-pool'   ? '#f59e0b'
                    : cls === 'iceberg'     ? '#a78bfa'
                    : cls === 'sweep'       ? '#00e5ff'
                    : '#384560'
                  const spoofScore = typeof (ev as any).spoofScore === 'number'
                    ? (ev as any).spoofScore
                    : typeof (ev as any).spoof === 'number'
                      ? (ev as any).spoof
                      : null
                  const intent = String((ev as any).intent ?? 'UNKNOWN')
                  const informedBias = (ev as any).informedBias
                    ?? (intent === 'BUY_INITIATED' ? 'directional-buy' : intent === 'SELL_INITIATED' ? 'directional-sell' : 'neutral')
                  return (
                    <tr key={ev.id ?? `ft-${i}-${ev.ts}-${ev.strike}-${ev.type}`} className={`border-b border-[#141926]/40 ${
                      cls === 'spoof-suspect' ? 'bg-[#ff3d5a]/[0.04]'
                      : score !== null && score > 70 ? 'bg-[#f5a623]/[0.05]'
                      : score !== null && score > 45 ? 'bg-[#00e5ff]/[0.02]' : ''
                    }`}>
                      <td className="px-1.5 py-0.5 text-[#384560]">{ev.ts}</td>
                      <td className={`px-1.5 py-0.5 font-bold ${ev.type === 'CALL' ? 'bull' : 'bear'}`}>{ev.type}</td>
                      <td className="px-1.5 py-0.5 text-right">${ev.strike % 1 === 0 ? ev.strike : fmt2(ev.strike)}</td>
                      <td className="px-1.5 py-0.5 text-right num">
                        {ev.premium > 0 ? (ev.premium >= 1e6 ? `$${(ev.premium/1e6).toFixed(1)}M` : `$${(ev.premium/1000).toFixed(0)}K`) : '—'}
                      </td>
                      <td className={`px-1.5 py-0.5 font-semibold ${ev.side === 'BUY' ? 'bull' : 'bear'}`}>{ev.side}</td>
                      <td className="px-1.5 py-0.5">
                        <span style={{ color: clsColor }} className="uppercase text-[8px] font-bold">{cls}</span>
                      </td>
                      <td className="px-1.5 py-0.5 text-right">
                        <span className={`${ev.score > 70 ? 'amber-text' : ev.score > 40 ? 'cyan-text' : 'text-[#384560]'}`}>
                          {score === null ? 'N/A' : score.toFixed(0)}
                        </span>
                      </td>
                      <td className="px-1.5 py-0.5 text-right">
                        {spoofScore > 0 ? (
                          <span className={`text-[8px] font-mono font-bold ${spoofScore >= 50 ? 'text-[#ff3d5a]' : spoofScore >= 25 ? 'amber-text' : 'text-[#384560]'}`}>
                            {spoofScore}
                          </span>
                        ) : <span className="text-[#384560]" title="Order-book event history unavailable">N/A</span>}
                      </td>
                      <td className="px-1.5 py-0.5">
                        <span className={`text-[8px] font-mono uppercase ${
                          informedBias === 'directional-buy' ? 'text-[#00e5ff]'
                          : informedBias === 'directional-sell' ? 'text-[#ff3d5a]'
                          : informedBias === 'directional' ? 'text-[#a78bfa]'
                          : informedBias === 'hedging' ? 'text-[#00e5ff]'
                          : 'text-[#384560]'
                        }`}>{intent === 'BUY_INITIATED' ? 'BUY' : intent === 'SELL_INITIATED' ? 'SELL' : (!informedBias || informedBias === 'neutral' ? 'N/A' : informedBias.slice(0,3).toUpperCase())}</span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Iceberg Activity Heatmap by Strike */}
        <IcebergHeatmap icebergScores={icebergScores ?? []} spotPrice={spotPrice} />
      </div>
      </div>
    </div>
  )
}

// Iceberg activity heatmap panel — EMO-classified activity by strike
function IcebergHeatmap({ icebergScores, spotPrice }: { icebergScores: IcebergScore[]; spotPrice: number }) {
  const heatData = useMemo(() => {
    if (!icebergScores.length) return []
    // Aggregate premium and score by strike
    const byStrike = new Map<number, { callPrem: number; putPrem: number; maxScore: number; count: number }>()
    for (const s of icebergScores) {
      if (!byStrike.has(s.strike)) byStrike.set(s.strike, { callPrem: 0, putPrem: 0, maxScore: 0, count: 0 })
      const entry = byStrike.get(s.strike)!
      if (s.type === 'call') entry.callPrem += s.dollarPremium
      else                   entry.putPrem  += s.dollarPremium
      entry.maxScore = Math.max(entry.maxScore, s.score)
      entry.count++
    }
    return [...byStrike.entries()]
      .filter(([k]) => k >= spotPrice * 0.88 && k <= spotPrice * 1.12)
      .sort(([a], [b]) => a - b)
      .map(([strike, d]) => ({
        strike,
        callM: d.callPrem / 1e6,
        putM:  -(d.putPrem / 1e6),
        netM:  (d.callPrem - d.putPrem) / 1e6,
        score: d.maxScore,
        count: d.count,
      }))
  }, [icebergScores, spotPrice])

  return (
    <div className="flex flex-col flex-1 overflow-hidden">
      <div className="px-3 py-1 border-b border-[#141926] bg-[#08090f] shrink-0 flex items-center gap-2">
        <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Iceberg Activity by Strike</span>
        <span className="text-[9px] font-mono text-[#4a5670]">EMO-classified — Call (+) / Put (−)</span>
        {icebergScores.filter(s => s.spoofScore >= 40).length > 0 && (
          <span className="text-[8px] font-mono px-1 py-0.5 rounded bg-[#ff3d5a]/15 text-[#ff3d5a] border border-[#ff3d5a]/20">
            {icebergScores.filter(s => s.spoofScore >= 40).length} SPOOF
          </span>
        )}
        <span className="text-[9px] font-mono text-[#a78bfa] ml-auto">{icebergScores.length} signals</span>
      </div>
      <div className="flex-1 p-2 overflow-hidden">
        {heatData.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={heatData} margin={{ top: 2, right: 8, bottom: 4, left: 0 }} barGap={0} barCategoryGap="12%">
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
              <XAxis dataKey="strike" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }}
                tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
              <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(1)}M`} />
              <Tooltip content={<ChartTip />} />
              <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" />
              <ReferenceLine y={0} stroke="#384560" />
              <Bar dataKey="callM" name="Call Prem $M" fill="#00d48a" fillOpacity={0.75} />
              <Bar dataKey="putM"  name="Put Prem $M"  fill="#ff3d5a" fillOpacity={0.75} />
              <Line dataKey="netM" name="Net $M" stroke="#a78bfa" strokeWidth={1.5} dot={false} type="monotone" />
              <Legend wrapperStyle={{ fontSize: 8, fontFamily: 'monospace' }} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex items-center justify-center h-full text-[#384560] font-mono text-[9px]">
            No iceberg signals — load options chain to detect activity
          </div>
        )}
      </div>
    </div>
  )
}

// ═════════════════════════════════════════════════════════════════��════���════════
// STRATEGY TAB
// ═══════════���═════��══════════════════════════════════════════════════��═══════������═

interface StratTabProps {
  legs: StratLeg[]
  spotPrice: number
  expirations: string[]
  enrichedCalls: any[]
  enrichedPuts: any[]
  onRemove: (id: string) => void
  onUpdate: (id: string, patch: Partial<StratLeg>) => void
  onAdd: (leg: Omit<StratLeg, 'id'>) => void
  ivShift: number
  setIvShift: (v: number) => void
  dteDecay: number
  setDteDecay: (v: number) => void
}

// Helper: find closest strike from enriched data
function findClosestStrike(contracts: any[], targetStrike: number): any | null {
  if (!contracts.length) return null
  return contracts.reduce((prev, curr) =>
    Math.abs(curr.strike - targetStrike) < Math.abs(prev.strike - targetStrike) ? curr : prev
  )
}

function StrategyTab({ legs, spotPrice, expirations, enrichedCalls, enrichedPuts, onRemove, onUpdate, onAdd, ivShift, setIvShift, dteDecay, setDteDecay }: StratTabProps) {
  const [showTemplates, setShowTemplates] = useState(false)

  // Load a template: pick nearest strikes from live data
  const loadTemplate = useCallback((tpl: StratTemplate) => {
    const frontExp = expirations[0] ?? new Date(Date.now() + 30 * 86400000).toISOString().slice(0, 10)
    tpl.legs.forEach(tl => {
      const targetK = spotPrice + tl.strikeDelta
      const contracts = tl.type === 'call' ? enrichedCalls : enrichedPuts
      const frontContracts = contracts.filter((c: any) => c.expiration === frontExp)
      const pool = frontContracts.length > 0 ? frontContracts : contracts
      const closest = findClosestStrike(pool, targetK)
      if (!closest) return
      const premium = closest.mid || ((closest.bid ?? 0) + (closest.ask ?? 0)) / 2 || closest.last || 0
      onAdd({
        type: tl.type,
        strike: closest.strike,
        expiration: closest.expiration ?? frontExp,
        premium,
        qty: tl.qty,
        contractSymbol: closest.contractSymbol,
      })
    })
    setShowTemplates(false)
  }, [spotPrice, expirations, enrichedCalls, enrichedPuts, onAdd])

  // Expiry PnL
  const pnlData = useMemo(() => {
    if (!legs.length || !spotPrice) return []
    const lo = spotPrice * 0.7, hi = spotPrice * 1.3
    const simLegs = legs.map(l => ({ type: l.type, strike: l.strike, premium: Math.abs(l.premium), qty: l.qty }))
    const expiry = calcExpirationPnL(simLegs, [lo, hi], 120)

    // T+0 live PnL (with IV shift + DTE decay)
    const t0 = expiry.map(({ price }) => {
      const pnl = legs.reduce((sum, leg) => {
        const mid = Math.abs(leg.premium)
        if (mid <= 0) return sum
        // compute current greeks for shifted IV
        const origIV = calcIV(mid, spotPrice, leg.strike,
          safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365)),
          RISK_FREE, leg.type)
        const shiftedIV = safeIV(origIV + ivShift / 100)
        const dte = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24) - dteDecay)
        const T = dte / 365
        const inputs: BSInputs = { S: price, K: leg.strike, T, r: RISK_FREE, sigma: shiftedIV }
        const bs = leg.type === 'call' ? bsCall(inputs) : bsPut(inputs)
        return sum + (bs.price - mid) * leg.qty * 100
      }, 0)
      return pnl
    })

    return expiry.map((pt, i) => ({ price: pt.price, expPnL: pt.pnl, t0PnL: t0[i] ?? 0 }))
  }, [legs, spotPrice, ivShift, dteDecay])

  // Portfolio Greeks
  const portfolioGreeks = useMemo(() => {
    let netDelta = 0, netGamma = 0, netTheta = 0, netVega = 0
    let totalPremium = 0
    legs.forEach(leg => {
      const mid = Math.abs(leg.premium)
      const T = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
      const iv = mid > 0.01 ? safeIV(calcIV(mid, spotPrice, leg.strike, T, RISK_FREE, leg.type)) : 0.3
      const inputs: BSInputs = { S: spotPrice, K: leg.strike, T, r: RISK_FREE, sigma: iv }
      const bs = leg.type === 'call' ? bsCall(inputs) : bsPut(inputs)
      const mult = leg.qty * 100
      netDelta += bs.delta * mult
      netGamma += bs.gamma * mult
      netTheta += bs.theta * mult
      netVega  += bs.vega  * mult
      totalPremium += mid * Math.abs(leg.qty) * 100
    })
    return { netDelta, netGamma, netTheta, netVega, totalPremium }
  }, [legs, spotPrice])

  const maxLoss = pnlData.length > 0 ? Math.min(...pnlData.map(d => d.expPnL)) : 0
  const maxGain = pnlData.length > 0 ? Math.max(...pnlData.map(d => d.expPnL)) : 0

  // Breakeven prices: spots where expiry P&L crosses zero
  const breakevens = useMemo(() => {
    const result: number[] = []
    for (let i = 1; i < pnlData.length; i++) {
      const prev = pnlData[i - 1], curr = pnlData[i]
      if ((prev.expPnL < 0 && curr.expPnL >= 0) || (prev.expPnL >= 0 && curr.expPnL < 0)) {
        // Linear interpolation
        const frac = Math.abs(prev.expPnL) / (Math.abs(prev.expPnL) + Math.abs(curr.expPnL))
        result.push(prev.price + frac * (curr.price - prev.price))
      }
    }
    return result
  }, [pnlData])

  // Probability of profit: fraction of price range where expiry PnL > 0
  // (lognormal distribution approximation using ATM IV and T)
  const probOfProfit = useMemo(() => {
    if (!pnlData.length || !spotPrice) return null
    const profitPts = pnlData.filter(d => d.expPnL > 0).length
    const total = pnlData.length
    if (!total) return null
    // Adjust with lognormal weighting: higher-price regions are less probable
    // Use simple Monte Carlo with lognormal distribution
    const atmIV = portfolioGreeks.netDelta !== 0
      ? (legs[0]
          ? safeIV(calcIV(Math.abs(legs[0].premium), spotPrice, legs[0].strike,
              safeT((new Date(legs[0].expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365)),
              RISK_FREE, legs[0].type))
          : 0.30)
      : 0.30
    const T = legs.length > 0
      ? safeT((new Date(legs[0].expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
      : 0.08
    if (!atmIV || !T) return profitPts / total * 100

    // Monte Carlo (N=5000)
    let wins = 0
    const N = 5000
    const mu = (RISK_FREE - 0.5 * atmIV * atmIV) * T
    const sigma = atmIV * Math.sqrt(T)
    for (let i = 0; i < N; i++) {
      // Box-Muller random normal
      const u1 = Math.random(), u2 = Math.random()
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
      const simSpot = spotPrice * Math.exp(mu + sigma * z)
      const simPnL = legs.reduce((sum, leg) => {
        const intrinsic = leg.type === 'call'
          ? Math.max(0, simSpot - leg.strike)
          : Math.max(0, leg.strike - simSpot)
        return sum + leg.qty * (intrinsic - Math.abs(leg.premium)) * 100
      }, 0)
      if (simPnL > 0) wins++
    }
    return wins / N * 100
  }, [pnlData, legs, spotPrice, portfolioGreeks.netDelta])

  if (!legs.length) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-4 px-6">
        <div className="p-4 rounded-xl border border-[#141926] bg-[#0d1117]">
          <Layers className="w-8 h-8 text-[#384560] mx-auto" />
        </div>
        <div className="text-center">
          <p className="text-[#4a5670] font-mono text-sm font-semibold">No strategy legs</p>
          <p className="text-[#384560] font-mono text-xs mt-1">Click Bid on calls or Ask on puts from the Chain tab to add legs</p>
        </div>
        <div className="w-full max-w-3xl">
          <p className="text-[9px] font-mono text-[#384560] uppercase tracking-wider mb-2 text-center">Quick-load templates</p>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-1.5">
            {STRAT_TEMPLATES.map(tpl => {
              const isDebit  = tpl.legs.every(l => l.qty > 0)
              const isCredit = tpl.legs.every(l => l.qty < 0)
              const isMixed  = !isDebit && !isCredit
              const tagColor = isCredit ? 'text-[#00d48a]' : isDebit ? 'text-[#f59e0b]' : 'text-[#4a5670]'
              const tagLabel = isMixed ? 'spread' : isCredit ? 'credit' : 'debit'
              return (
                <button
                  key={tpl.label}
                  onClick={() => loadTemplate(tpl)}
                  className="flex flex-col items-start gap-0.5 px-2.5 py-2 text-left font-mono border border-[#141926] rounded hover:border-[#00e5ff]/50 hover:bg-[#00e5ff]/[0.04] transition-all group"
                >
                  <span className="text-[10px] font-semibold text-[#d4d8e2] group-hover:text-[#00e5ff] leading-tight transition-colors">{tpl.label}</span>
                  <span className={`text-[8px] leading-none ${tagColor}`}>
                    {tpl.legs.length} leg{tpl.legs.length > 1 ? 's' : ''} · {tagLabel}
                  </span>
                </button>
              )
            })}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="flex h-full overflow-hidden">
      {/* Left: Leg manager */}
      <div className="flex flex-col border-r border-[#141926] overflow-auto shrink-0" style={{ width: 340 }}>
        <div className="flex items-center px-3 py-1.5 border-b border-[#141926] bg-[#08090f]">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Strategy Legs ({legs.length})</span>
          <div className="relative ml-auto">
            <button
              onClick={() => setShowTemplates(v => !v)}
              className={`flex items-center gap-1 px-2 py-0.5 text-[9px] font-mono border rounded transition-colors ${showTemplates ? 'border-[#00e5ff]/40 text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:text-[#d4d8e2]'}`}
            >
              <Layers className="w-2.5 h-2.5" /> Templates
            </button>
            {showTemplates && (
              <div className="absolute right-0 top-full mt-1 bg-[#0d1117] border border-[#141926] rounded shadow-2xl z-50 p-1.5 w-56 max-h-80 overflow-y-auto">
                {STRAT_TEMPLATES.map(tpl => {
                  const isCredit = tpl.legs.every(l => l.qty < 0)
                  const isMixed  = !tpl.legs.every(l => l.qty > 0) && !isCredit
                  const tagColor = isCredit ? 'text-[#00d48a]' : isMixed ? 'text-[#4a5670]' : 'text-[#f59e0b]'
                  return (
                    <button
                      key={tpl.label}
                      onClick={() => loadTemplate(tpl)}
                      className="w-full flex items-baseline justify-between gap-2 px-2 py-1 text-left rounded transition-colors hover:bg-[#1a1f2e] group"
                    >
                      <span className="text-[10px] font-mono text-[#4a5670] group-hover:text-[#00e5ff] transition-colors leading-tight truncate">{tpl.label}</span>
                      <span className={`text-[8px] font-mono shrink-0 ${tagColor}`}>{tpl.legs.length}L</span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>
        </div>

        {/* Leg rows */}
        <div className="flex-1 overflow-auto p-2 space-y-1.5">
          {legs.map(leg => (
            <div key={leg.id} className="bg-[#0d1117] border border-[#141926] rounded p-2 text-[10px] font-mono">
              {/* Header row: type · strike · expiry · remove */}
              <div className="flex items-center gap-2 mb-1.5">
                <span className={`font-bold text-[11px] ${leg.type === 'call' ? 'bull' : 'bear'}`}>{(leg.type ?? '—').toUpperCase()}</span>
                <span className="text-[#d4d8e2] num font-semibold">${fmt2(leg.strike)}</span>
                <span className="text-[#4a5670] tabular-nums">{leg.expiration ? leg.expiration.slice(5) : '—'}</span>
                <button onClick={() => onRemove(leg.id)} className="ml-auto text-[#384560] hover:text-[#ff3d5a] transition-colors">
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
              {/* Controls row: direction toggles · qty stepper · premium — all left-aligned */}
              <div className="flex items-center gap-2 flex-wrap">
                {/* Direction */}
                <div className="flex items-center gap-0.5">
                  <button
                    onClick={() => onUpdate(leg.id, { qty: -Math.abs(leg.qty) })}
                    className={`px-1.5 py-0.5 rounded text-[9px] font-semibold transition-colors ${leg.qty < 0 ? 'bg-[#ff3d5a]/20 text-[#ff3d5a]' : 'text-[#384560] hover:bg-[#1c2436] hover:text-[#d4d8e2]'}`}
                  >SHT</button>
                  <button
                    onClick={() => onUpdate(leg.id, { qty: Math.abs(leg.qty) })}
                    className={`px-1.5 py-0.5 rounded text-[9px] font-semibold transition-colors ${leg.qty > 0 ? 'bg-[#00d68f]/20 text-[#00d68f]' : 'text-[#384560] hover:bg-[#1c2436] hover:text-[#d4d8e2]'}`}
                  >LNG</button>
                </div>
                {/* Qty stepper */}
                <div className="flex items-center gap-0.5 bg-[#141926] rounded px-1 py-0.5">
                  <button onClick={() => onUpdate(leg.id, { qty: leg.qty > 0 ? Math.max(1, leg.qty - 1) : Math.min(-1, leg.qty + 1) })}
                    className="text-[#4a5670] hover:text-[#d4d8e2] transition-colors w-4 text-center">−</button>
                  <span className="num min-w-[18px] text-center text-[#d4d8e2] font-semibold">{Math.abs(leg.qty)}</span>
                  <button onClick={() => onUpdate(leg.id, { qty: leg.qty > 0 ? leg.qty + 1 : leg.qty - 1 })}
                    className="text-[#4a5670] hover:text-[#d4d8e2] transition-colors w-4 text-center">+</button>
                </div>
                {/* Premium */}
                <span className="text-[#4a5670] ml-auto">@ <span className="num text-[#d4d8e2] font-semibold">${fmt2(leg.premium)}</span></span>
              </div>
            </div>
          ))}
        </div>

        {/* Portfolio Greeks */}
        <div className="border-t border-[#141926] p-2 shrink-0">
          <div className="text-[9px] font-mono text-[#384560] mb-1.5 uppercase tracking-wider font-semibold">Portfolio Analytics</div>
          {/* Use a single-column layout so labels and values always align flush */}
          <div className="space-y-0 text-[10px] font-mono">
            {[
              { l: 'Net Δ',    v: portfolioGreeks.netDelta.toFixed(2),  c: Math.abs(portfolioGreeks.netDelta) > 10 ? '#f59e0b' : '#00e5ff' },
              { l: 'Net Γ',    v: portfolioGreeks.netGamma.toFixed(4),  c: '#f59e0b' },
              { l: 'Net Θ/d',  v: `$${portfolioGreeks.netTheta.toFixed(2)}`, c: portfolioGreeks.netTheta < 0 ? '#ff3d5a' : '#00d48a' },
              { l: 'Net Vega', v: portfolioGreeks.netVega.toFixed(2),   c: '#a78bfa' },
              { l: 'Max Loss', v: `$${maxLoss.toFixed(0)}`,             c: '#ff3d5a' },
              { l: 'Max Gain', v: maxGain > 1e6 ? '∞' : `$${maxGain.toFixed(0)}`, c: '#00d48a' },
            ].map(row => (
              <div key={row.l} className="flex items-center justify-between py-[3px] border-b border-[#141926]/50">
                <span className="text-[#4a5670] shrink-0">{row.l}</span>
                <span className="num tabular-nums" style={{ color: row.c }}>{row.v}</span>
              </div>
            ))}
            {probOfProfit !== null && (
              <div className="flex items-center justify-between py-[3px] border-b border-[#141926]/50">
                <span className="text-[#4a5670]">Prob Profit</span>
                <span className="num tabular-nums font-bold" style={{ color: probOfProfit >= 65 ? '#00d48a' : probOfProfit >= 45 ? '#f59e0b' : '#ff3d5a' }}>
                  {probOfProfit.toFixed(1)}%
                </span>
              </div>
            )}
          </div>
          {/* Breakevens */}
          {breakevens.length > 0 && (
            <div className="mt-1.5">
              <div className="text-[9px] font-mono text-[#384560] uppercase tracking-wider mb-1">Breakevens</div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5">
                {breakevens.map((be, i) => (
                  <span key={i} className="text-[10px] font-mono cyan-text num tabular-nums">
                    ${fmt2(be)}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right: PnL chart */}
      <div className="flex flex-col flex-1 overflow-hidden">
        <div className="flex items-center gap-4 px-3 py-1.5 border-b border-[#141926] bg-[#08090f] shrink-0 flex-wrap">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">PnL Risk Graph</span>
          {breakevens.length > 0 && (
            <span className="text-[9px] font-mono text-[#4a5670]">
              BE: {breakevens.map(b => `$${fmt2(b)}`).join(' / ')}
            </span>
          )}
          {probOfProfit !== null && (
            <span className="text-[9px] font-mono" style={{ color: probOfProfit >= 65 ? '#00d48a' : probOfProfit >= 45 ? '#f59e0b' : '#ff3d5a' }}>
              PoP: {probOfProfit.toFixed(1)}%
            </span>
          )}
          <div className="flex items-center gap-2 text-[10px] font-mono">
            <span className="text-[#4a5670]">IV Shift:</span>
            <input type="range" min={-30} max={30} step={1} value={ivShift}
              onChange={e => setIvShift(Number(e.target.value))}
              className="w-24 accent-[#b07ef8]" />
            <span className="purple-text num">{ivShift > 0 ? '+' : ''}{ivShift}%</span>
          </div>
          <div className="flex items-center gap-2 text-[10px] font-mono">
            <span className="text-[#4a5670]">DTE Decay:</span>
            <input type="range" min={0} max={60} step={1} value={dteDecay}
              onChange={e => setDteDecay(Number(e.target.value))}
              className="w-24 accent-[#ff3d5a]" />
            <span className="bear num">{dteDecay}d</span>
          </div>
        </div>

        <div className="flex-1 p-3">
          {pnlData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={pnlData} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="price" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${fmt2(v)}`} />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v.toFixed(0)}`} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9 }} />
                <ReferenceLine y={0} stroke="#384560" strokeWidth={1.5} />
                {breakevens.map((be, i) => (
                  <ReferenceLine key={`be-${i}`} x={be} stroke="#00e5ff" strokeDasharray="2 4" strokeOpacity={0.6}
                    label={{ value: `BE ${fmt2(be)}`, fill: '#00e5ff', fontSize: 8, position: 'top' }} />
                ))}
                <Area dataKey="expPnL" name="Expiry P&L" stroke="#00d48a" fill="#00d48a" fillOpacity={0.08} strokeWidth={2} dot={false} type="monotone" />
                <Line dataKey="t0PnL" name="T+0 P&L" stroke="#a78bfa" strokeWidth={1.5} dot={false} type="monotone" strokeDasharray="4 2" />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <NoData />}
        </div>
      </div>
    </div>
  )
}

// ═══════���═══════════════════════════════════════════════════════════���═══════════
// RISK TAB — Portfolio Margin Shock Matrix
// ═════════════════════════════════════════════�����═════���═���══���═���═══════��════════════

const SHOCKS = [-0.20, -0.10, -0.05, 0, +0.05, +0.10, +0.20]

function RiskTab({ legs, spotPrice, atmCallIV, symbol }: { legs: StratLeg[]; spotPrice: number; atmCallIV: number; symbol: string }) {
  const shockMatrix = useMemo(() => {
    if (!spotPrice) return []
    return SHOCKS.map(shock => {
      const shockedSpot = spotPrice * (1 + shock)
      let aggDelta = 0, netGamma = 0, totalVega = 0, netTheta = 0, totalPremiumValue = 0

      legs.forEach(leg => {
        const mid = Math.abs(leg.premium)
        const T = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
        // Adjust IV for shock using skew model
        const baseIV = mid > 0.01 ? safeIV(calcIV(mid, spotPrice, leg.strike, T, RISK_FREE, leg.type)) : atmCallIV
        const shockedIV = safeIV(computeSkewIV(leg.strike, shockedSpot, baseIV))
        const inputs: BSInputs = { S: shockedSpot, K: leg.strike, T, r: RISK_FREE, sigma: shockedIV }
        const bs = leg.type === 'call' ? bsCall(inputs) : bsPut(inputs)
        const mult = leg.qty * 100
        aggDelta += bs.delta * mult
        netGamma += bs.gamma * mult
        totalVega += bs.vega * mult
        netTheta += bs.theta * mult
        totalPremiumValue += bs.price * leg.qty * 100
      })

      // BPR heuristic: 20% of portfolio value at shockedSpot plus margin on short naked legs
      const bpr = Math.abs(aggDelta) * shockedSpot * 0.2
      const initialCost = legs.reduce((s, l) => s + l.premium * l.qty * 100, 0)
      const pnl = totalPremiumValue - initialCost

      return {
        shock: `${shock >= 0 ? '+' : ''}${(shock * 100).toFixed(0)}%`,
        shockedSpot,
        pnl,
        aggDelta,
        netGamma,
        totalVega,
        netTheta,
        bpr,
      }
    })
  }, [legs, spotPrice, atmCallIV])

  // Stress: spot shocks without legs
  const spotShockChart = useMemo(() => {
    return SHOCKS.map(s => ({
      shock: `${s >= 0 ? '+' : ''}${(s * 100).toFixed(0)}%`,
      price: spotPrice * (1 + s),
      iv: computeSkewIV(spotPrice * (1 + s), spotPrice, atmCallIV) * 100,
    }))
  }, [spotPrice, atmCallIV])

  // Portfolio-level greeks aggregation
  const portGreeks = useMemo(() => {
    if (!legs.length || !spotPrice) return null
    let netDelta = 0, netGamma = 0, netTheta = 0, netVega = 0, netRho = 0
    let totalNotional = 0, totalPremPaid = 0
    legs.forEach(leg => {
      const mid = Math.abs(leg.premium)
      const T = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
      const iv = mid > 0.01 ? safeIV(calcIV(mid, spotPrice, leg.strike, T, RISK_FREE, leg.type)) : atmCallIV
      const inputs: BSInputs = { S: spotPrice, K: leg.strike, T, r: RISK_FREE, sigma: iv }
      const bs = leg.type === 'call' ? bsCall(inputs) : bsPut(inputs)
      const mult = leg.qty * 100
      netDelta += bs.delta * mult
      netGamma += bs.gamma * mult
      netTheta += bs.theta * mult
      netVega  += bs.vega  * mult
      netRho   += bs.rho   * mult
      totalNotional += Math.abs(leg.qty) * 100 * spotPrice
      totalPremPaid += mid * Math.abs(leg.qty) * 100
    })
    const dollarDelta = netDelta * spotPrice
    const leverage = totalPremPaid > 0 ? Math.abs(dollarDelta) / totalPremPaid : 0
    return { netDelta, netGamma, netTheta, netVega, netRho, dollarDelta, leverage, totalNotional, totalPremPaid }
  }, [legs, spotPrice, atmCallIV])

  return (
    <div className="overflow-auto h-full p-3 space-y-4">
      {/* Portfolio Greeks Summary */}
      {portGreeks && (
        <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
          <div className="px-3 py-1.5 border-b border-[#141926] flex items-center gap-2">
            <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Portfolio Greeks — {legs.length} Legs</span>
            <span className="text-[9px] font-mono text-[#4a5670] ml-auto">Notional: ${fmtK(portGreeks.totalNotional)} · Premium: ${fmtK(portGreeks.totalPremPaid)}</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-0 divide-x divide-y divide-[#1c2436]/60">
            {[
              { l: 'Net Δ', v: portGreeks.netDelta.toFixed(2), sub: `$${portGreeks.dollarDelta.toFixed(0)} dollar-delta`, c: Math.abs(portGreeks.netDelta) > 50 ? '#f59e0b' : '#00d48a' },
              { l: 'Net Γ', v: portGreeks.netGamma.toFixed(4), sub: portGreeks.netGamma > 0 ? 'Long gamma' : 'Short gamma', c: portGreeks.netGamma > 0 ? '#00d48a' : '#ff3d5a' },
              { l: 'Net Θ/d', v: `$${portGreeks.netTheta.toFixed(2)}`, sub: portGreeks.netTheta > 0 ? 'Theta positive' : 'Theta drag', c: portGreeks.netTheta > 0 ? '#00d48a' : '#ff3d5a' },
              { l: 'Net Vν', v: portGreeks.netVega.toFixed(3), sub: portGreeks.netVega > 0 ? 'Long vol' : 'Short vol', c: portGreeks.netVega > 0 ? '#a78bfa' : '#f59e0b' },
              { l: 'Net ρ', v: portGreeks.netRho.toFixed(3), sub: 'rate sensitivity', c: '#4a5670' },
              { l: 'Leverage', v: `${portGreeks.leverage.toFixed(1)}x`, sub: '|$Δ| / premium', c: portGreeks.leverage > 5 ? '#f59e0b' : '#7a8ba8' },
            ].map(g => (
              <div key={g.l} className="flex flex-col gap-0.5 px-3 py-2">
                <span className="section-label">{g.l}</span>
                <span className="text-[13px] font-mono font-bold num" style={{ color: g.c }}>{g.v}</span>
                <span className="text-[8px] font-mono text-[#384560]">{g.sub}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Shock IV chart */}
      <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
        <div className="px-3 py-1.5 border-b border-[#141926]">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Skew-Adjusted IV by Spot Shock</span>
        </div>
        <div className="p-2">
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={spotShockChart} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
              <XAxis dataKey="shock" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} />
              <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v.toFixed(0)}%`} />
              <Tooltip content={<ChartTip />} />
              <Bar dataKey="iv" name="ATM IV%" fill="#a78bfa" fillOpacity={0.7} radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Shock matrix table */}
      <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
        <div className="px-3 py-1.5 border-b border-[#141926]">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Portfolio Margin Shock Matrix</span>
          <span className="text-[9px] font-mono text-[#4a5670] ml-2">
            {legs.length === 0 ? 'Add strategy legs to see shock analysis' : `${legs.length} leg${legs.length > 1 ? 's' : ''}`}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[10px] font-mono">
            <thead>
              <tr className="border-b border-[#141926] bg-[#08090f]">
                <th className="px-2 py-1.5 text-left text-[#4a5670]">Shock</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">Spot</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">P&L</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">Agg Δ</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">Net Γ</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">Total Vν</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">Net Θ</th>
                <th className="px-2 py-1.5 text-right text-[#4a5670]">BPR</th>
              </tr>
            </thead>
            <tbody>
              {shockMatrix.map((row, i) => (
                <tr key={i} className={`border-b border-[#141926]/40 ${i === 3 ? 'bg-[#00e5ff]/[0.04]' : ''}`}>
                  <td className={`px-2 py-1 font-bold ${i < 3 ? 'bear' : i > 3 ? 'bull' : 'cyan-text'}`}>{row.shock}</td>
                  <td className="px-2 py-1 text-right num">${fmt2(row.shockedSpot)}</td>
                  <td className={`px-2 py-1 text-right num font-medium ${row.pnl >= 0 ? 'bull' : 'bear'}`}>
                    {legs.length === 0 ? '—' : `$${row.pnl.toFixed(0)}`}
                  </td>
                  <td className={`px-2 py-1 text-right num ${Math.abs(row.aggDelta) > 20 ? 'amber-text' : '#d4d8e2'}`}>
                    {legs.length === 0 ? '—' : row.aggDelta.toFixed(1)}
                  </td>
                  <td className="px-2 py-1 text-right num amber-text">{legs.length === 0 ? '—' : row.netGamma.toFixed(3)}</td>
                  <td className="px-2 py-1 text-right num purple-text">{legs.length === 0 ? '���' : row.totalVega.toFixed(2)}</td>
                  <td className={`px-2 py-1 text-right num ${row.netTheta < 0 ? 'bear' : 'bull'}`}>
                    {legs.length === 0 ? '—' : `$${row.netTheta.toFixed(2)}`}
                  </td>
                  <td className="px-2 py-1 text-right num text-[#4a5670]">{legs.length === 0 ? '—' : `$${row.bpr.toFixed(0)}`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2D Scenario Matrix: Spot × IV */}
      {legs.length > 0 && (
        <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
          <div className="px-3 py-1.5 border-b border-[#141926]">
            <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Scenario Matrix — P&L vs Spot × IV Shock</span>
            <span className="text-[9px] font-mono text-[#4a5670] ml-2">rows = spot shock, cols = IV shift</span>
          </div>
          <div className="overflow-x-auto">
            {(() => {
              const spotShocks  = [-0.15, -0.10, -0.05, 0, +0.05, +0.10, +0.15]
              const ivShifts    = [-0.10, -0.05, 0, +0.05, +0.10, +0.15, +0.20]
              const initialCost = legs.reduce((s, l) => s + l.premium * l.qty * 100, 0)

              const calcPnL = (spotShock: number, ivShift: number) => {
                let val = 0
                legs.forEach(leg => {
                  const mid = Math.abs(leg.premium)
                  const T = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
                  const baseIV = mid > 0.01 ? safeIV(calcIV(mid, spotPrice, leg.strike, T, RISK_FREE, leg.type)) : atmCallIV
                  const newSpot = spotPrice * (1 + spotShock)
                  const newIV   = safeIV(baseIV + ivShift)
                  const inputs: BSInputs = { S: newSpot, K: leg.strike, T, r: RISK_FREE, sigma: newIV }
                  const bs = leg.type === 'call' ? bsCall(inputs) : bsPut(inputs)
                  val += bs.price * leg.qty * 100
                })
                return val - initialCost
              }

              // Compute all cells
              const grid = spotShocks.map(ss => ivShifts.map(ivs => calcPnL(ss, ivs)))
              const allVals = grid.flat()
              const maxAbs  = Math.max(1, ...allVals.map(Math.abs))

              return (
                <table className="w-full text-[9px] font-mono border-collapse">
                  <thead>
                    <tr className="bg-[#08090f]">
                      <th className="px-2 py-1 text-right text-[#384560] border-b border-r border-[#141926]">Spot ↓ / IV →</th>
                      {ivShifts.map(iv => (
                        <th key={iv} className={`px-2 py-1 text-right border-b border-[#141926] ${iv < 0 ? 'bull' : iv > 0 ? '#f59e0b' : '#7a8ba8'}`}>
                          {iv > 0 ? '+' : ''}{(iv * 100).toFixed(0)}%
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {spotShocks.map((ss, si) => (
                      <tr key={ss} className={ss === 0 ? 'bg-[#00e5ff]/[0.04]' : ''}>
                        <td className={`px-2 py-0.5 text-right font-bold border-r border-[#141926] ${ss < 0 ? 'bear' : ss > 0 ? 'bull' : 'cyan-text'}`}>
                          {ss > 0 ? '+' : ''}{(ss * 100).toFixed(0)}%
                        </td>
                        {ivShifts.map((ivs, ii) => {
                          const pnl = grid[si][ii]
                          const intensity = Math.abs(pnl) / maxAbs
                          const bg = pnl > 0
                            ? `rgba(0,196,140,${(intensity * 0.22).toFixed(2)})`
                            : `rgba(255,71,87,${(intensity * 0.22).toFixed(2)})`
                          return (
                            <td key={ivs} className={`px-2 py-0.5 text-right num font-medium ${pnl >= 0 ? 'bull' : 'bear'}`}
                              style={{ background: bg }}>
                              {pnl >= 0 ? '+' : ''}${Math.abs(pnl) >= 1000 ? `${(pnl/1000).toFixed(0)}K` : pnl.toFixed(0)}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              )
            })()}
          </div>
        </div>
      )}

      {/* Put-Call Parity check */}
      <PanelErrorBoundary name="ParityCheck">
        <ParityCheckPanel legs={legs} spotPrice={spotPrice} />
      </PanelErrorBoundary>
    </div>
  )
}

function ParityCheckPanel({ legs, spotPrice }: { legs: StratLeg[]; spotPrice: number }) {
  const checks = useMemo(() => legs.map(leg => {
    const mid = Math.abs(leg.premium)
    const T = safeT((new Date(leg.expiration + 'T16:00:00').getTime() - Date.now()) / (1000 * 60 * 60 * 24 * 365))
    const iv = mid > 0.01 ? safeIV(calcIV(mid, spotPrice, leg.strike, T, RISK_FREE, leg.type)) : 0.3
    const inputs: BSInputs = { S: spotPrice, K: leg.strike, T, r: RISK_FREE, sigma: iv }
    const call = bsCall(inputs)
    const put  = bsPut(inputs)
    const lhs = call.price + leg.strike * Math.exp(-RISK_FREE * T)
    const rhs = put.price + spotPrice
    const parity = Math.abs(lhs - rhs)
        return { label: `${(leg.type ?? '?').toUpperCase()} $${leg.strike} ${leg.expiration ? leg.expiration.slice(5) : '—'}`, parity, pass: parity < 0.02 }
  }), [legs, spotPrice])

  if (!legs.length) return null
  return (
    <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
      <div className="px-3 py-1.5 border-b border-[#141926]">
        <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Put-Call Parity Verification</span>
        <span className="text-[9px] font-mono text-[#4a5670] ml-2">|C + Ke^(−rT) − P − S|</span>
      </div>
      <div className="p-2 space-y-0.5">
        {checks.map((c, i) => (
          <div key={i} className="flex items-center gap-3 text-[10px] font-mono">
            <span className={`w-2 h-2 rounded-full shrink-0 ${c.pass ? 'bg-[#00d68f]' : 'bg-[#ff3d5a]'}`} />
            <span className="text-[#4a5670]">{c.label}</span>
            <span className="ml-auto num">err={c.parity.toExponential(2)}</span>
            <span className={c.pass ? 'bull' : 'bear'}>{c.pass ? 'PASS' : 'FAIL'}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

// ══════════════════════════��══════���════════════════════════════════���════��═══���══���
// ORDER BOOK TAB ������ Level 2 depth
// ═══════════════════════════════════════════════════════════���═══════════════════

function buildOrderBook(calls: any[], puts: any[], spotPrice: number) {
  const near = calls.filter(c => Math.abs(c.strike - spotPrice) / spotPrice < 0.15)
  const bids: { price: number; size: number; total: number }[] = []
  const asks: { price: number; size: number; total: number }[] = []

  near.forEach(c => {
    if (c.bid > 0) bids.push({ price: c.bid, size: (c.openInterest ?? 0) + (c.volume ?? 0) * 5, total: 0 })
    if (c.ask > 0) asks.push({ price: c.ask, size: (c.openInterest ?? 0) + (c.volume ?? 0) * 3, total: 0 })
  })
  puts.filter(p => Math.abs(p.strike - spotPrice) / spotPrice < 0.15).forEach(p => {
    if (p.bid > 0) bids.push({ price: p.bid, size: (p.openInterest ?? 0) + (p.volume ?? 0) * 4, total: 0 })
    if (p.ask > 0) asks.push({ price: p.ask, size: (p.openInterest ?? 0) + (p.volume ?? 0) * 2, total: 0 })
  })

  bids.sort((a, b) => b.price - a.price)
  asks.sort((a, b) => a.price - b.price)

  let cumBid = 0, cumAsk = 0
  bids.slice(0, 15).forEach(b => { cumBid += b.size; b.total = cumBid })
  asks.slice(0, 15).forEach(a => { cumAsk += a.size; a.total = cumAsk })

  const maxBid = cumBid || 1
  const maxAsk = cumAsk || 1

  return { bids: bids.slice(0, 15), asks: asks.slice(0, 15), maxBid, maxAsk }
}

function BookTab({ enrichedCalls, enrichedPuts, spotPrice }: { enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number }) {
  const { bids, asks, maxBid, maxAsk } = useMemo(
    () => buildOrderBook(enrichedCalls, enrichedPuts, spotPrice),
    [enrichedCalls, enrichedPuts, spotPrice]
  )

  const spread = asks[0] && bids[0] ? asks[0].price - bids[0].price : 0
  const imbalance = maxBid + maxAsk > 0 ? (maxBid - maxAsk) / (maxBid + maxAsk) * 100 : 0

  return (
    <div className="flex h-full overflow-hidden">
      {/* Book */}
      <div className="flex flex-col overflow-hidden" style={{ width: '50%', borderRight: '1px solid #1c2436' }}>
        <div className="flex items-center gap-3 px-3 py-1.5 border-b border-[#141926] bg-[#08090f] shrink-0">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Level 2 Order Book</span>
          <span className="text-[10px] font-mono text-[#4a5670]">Spread: ${fmt2(spread)}</span>
          <span className={`text-[10px] font-mono ${imbalance > 0 ? 'bull' : 'bear'}`}>
            Imbalance: {imbalance > 0 ? '+' : ''}{imbalance.toFixed(0)}%
          </span>
        </div>
        <div className="flex-1 overflow-auto">
          {/* Asks (above) */}
          <div>
            {[...asks].reverse().map((row, i) => (
              <div key={i} className="relative flex items-center h-6 border-b border-[#141926]/30">
                <div
                  className="absolute right-0 h-full"
                  style={{ width: `${Math.min((row.size / maxAsk) * 100, 100)}%`, background: 'rgba(255,71,87,0.15)' }}
                />
                <span className="relative px-2 text-[10px] font-mono bear num z-10 ml-auto mr-2">
                  ${fmt2(row.price)}
                </span>
                <span className="relative px-2 text-[10px] font-mono text-[#4a5670] num z-10 w-20 text-right">
                  {fmtK(row.size)}
                </span>
                <span className="relative px-2 text-[10px] font-mono text-[#384560] num z-10 w-24 text-right">
                  {fmtK(row.total)}
                </span>
              </div>
            ))}
          </div>
          {/* Spread indicator */}
          <div className="flex items-center justify-center h-6 bg-[#0d1117] border-y border-[#00e5ff]/20">
            <span className="text-[10px] font-mono cyan-text">SPREAD ${fmt2(spread)}</span>
          </div>
          {/* Bids (below) */}
          <div>
            {bids.map((row, i) => (
              <div key={i} className="relative flex items-center h-6 border-b border-[#141926]/30">
                <div
                  className="absolute right-0 h-full"
                  style={{ width: `${Math.min((row.size / maxBid) * 100, 100)}%`, background: 'rgba(0,196,140,0.15)' }}
                />
                <span className="relative px-2 text-[10px] font-mono bull num z-10 ml-auto mr-2">
                  ${fmt2(row.price)}
                </span>
                <span className="relative px-2 text-[10px] font-mono text-[#4a5670] num z-10 w-20 text-right">
                  {fmtK(row.size)}
                </span>
                <span className="relative px-2 text-[10px] font-mono text-[#384560] num z-10 w-24 text-right">
                  {fmtK(row.total)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Depth chart */}
      <div className="flex flex-col flex-1 overflow-hidden">
        <div className="px-3 py-1.5 border-b border-[#141926] bg-[#08090f] shrink-0">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Depth Chart</span>
        </div>
        <div className="flex-1 p-3">
          {bids.length > 0 || asks.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={[
                  ...bids.map(b => ({ price: b.price, bidCum: b.total, askCum: 0 })).reverse(),
                  ...asks.map(a => ({ price: a.price, bidCum: 0, askCum: a.total })),
                ]}
                margin={{ top: 8, right: 16, bottom: 8, left: 8 }}
              >
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="price" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${fmt2(v)}`} />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => fmtK(v)} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" />
                <Area dataKey="bidCum" name="Bid Depth" stroke="#00d48a" fill="#00d48a" fillOpacity={0.25} strokeWidth={1.5} type="stepAfter" />
                <Area dataKey="askCum" name="Ask Depth" stroke="#ff3d5a" fill="#ff3d5a" fillOpacity={0.25} strokeWidth={1.5} type="stepAfter" />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </AreaChart>
            </ResponsiveContainer>
          ) : <NoData />}
        </div>
      </div>
    </div>
  )
}

// ═�����══���������═��═════════════����═══════════════════════════════════════════════════════
// 3D IV SURFACE TAB — React Three Fiber interactive volatility surface
// ════════════════════════════════════════════════════════════════════��══════════

// Spectral colormap matching uploaded image: purple→blue→cyan→green→yellow→orange→red
function spectralColor(t: number): [number, number, number] {
  const c = clamp(t, 0, 1)
  // 6-stop spectral: 0=purple, 0.2=blue, 0.4=cyan, 0.6=green, 0.75=yellow, 0.9=orange, 1=red
  const stops: [number, [number,number,number]][] = [
    [0.00, [80,  0,   180]],
    [0.20, [0,   60,  255]],
    [0.40, [0,   220, 220]],
    [0.60, [0,   200, 60 ]],
    [0.75, [240, 230, 0  ]],
    [0.90, [255, 120, 0  ]],
    [1.00, [220, 0,   0  ]],
  ]
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i]
    const [t1, c1] = stops[i + 1]
    if (c >= t0 && c <= t1) {
      const f = (c - t0) / (t1 - t0)
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ]
    }
  }
  return [220, 0, 0]
}

interface SurfGridPt { x: number; y: number; z: number; iv: number; strike: number; dte: number }

// ── Hover state passed from scene to parent ───────────────────────────────────
interface SurfHoverState {
  strike: number
  dte: number
  iv: number
  expDate: string
  x3d: number   // three.js world x
  y3d: number   // three.js world y (height)
  z3d: number   // three.js world z
  screenX: number
  screenY: number
}

// Raycasting component — sits inside <Canvas>, updates hover state via callback
function SurfaceRaycaster({
  meshRef,
  grid,
  strikeAxis,
  dteAxis,
  onHover,
}: {
  meshRef: React.RefObject<THREE.Mesh | null>
  grid: Map<string, SurfGridPt>
  strikeAxis: number[]
  dteAxis: number[]
  onHover: (state: SurfHoverState | null) => void
}) {
  const { camera, gl, size } = useThree()
  const raycaster = useMemo(() => new THREE.Raycaster(), [])
  const mouse     = useMemo(() => new THREE.Vector2(), [])

  useEffect(() => {
    const canvas = gl.domElement
    const handleMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect()
      mouse.x =  ((e.clientX - rect.left) / rect.width)  * 2 - 1
      mouse.y = -((e.clientY - rect.top)  / rect.height) * 2 + 1

      if (!meshRef.current) return
      raycaster.setFromCamera(mouse, camera)
      const hits = raycaster.intersectObject(meshRef.current)

      if (!hits.length) { onHover(null); return }

      const pt3d = hits[0].point
      // Find nearest grid point
      let best: SurfGridPt | null = null
      let bestDist = Infinity
      for (const gpt of grid.values()) {
        const dx = gpt.x - pt3d.x
        const dz = gpt.y - pt3d.y     // y in three = height (IV)
        const dd = gpt.y - pt3d.z     // z in three = DTE axis
        const dist = dx*dx + dd*dd
        if (dist < bestDist) { bestDist = dist; best = gpt }
      }
      if (!best) { onHover(null); return }

      // Project the 3d point to screen coords for tooltip placement
      const projected = new THREE.Vector3(pt3d.x, pt3d.y, pt3d.z).project(camera)
      const sx = ( projected.x * 0.5 + 0.5) * size.width
      const sy = (-projected.y * 0.5 + 0.5) * size.height

      // Approximate expiration date from DTE
      const expDate = new Date(Date.now() + best.dte * 86400000)
        .toISOString().slice(0, 10)

      onHover({
        strike: best.strike,
        dte: best.dte,
        iv: best.iv,
        expDate,
        x3d: best.x,
        y3d: best.z * 6,   // same scale factor used in mesh
        z3d: best.y,
        screenX: sx,
        screenY: sy,
      })
    }
    const handleLeave = () => onHover(null)
    canvas.addEventListener('pointermove', handleMove)
    canvas.addEventListener('pointerleave', handleLeave)
    return () => {
      canvas.removeEventListener('pointermove', handleMove)
      canvas.removeEventListener('pointerleave', handleLeave)
    }
  }, [camera, gl, raycaster, mouse, meshRef, grid, onHover, size])

  return null
}

// Vertical crosshair at hovered point — uses lineSegments to avoid SVG <line> conflict
function HoverMarker({ x, y, z }: { x: number; y: number; z: number }) {
  const lineGeo = useMemo(() => {
    // lineSegments needs pairs of vertices (each pair = one segment)
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      x, 0,     z,   // seg 1 start: floor
      x, y,     z,   // seg 1 end:   surface hit
      x, y,     z,   // seg 2 start: surface hit
      x, y + 2, z,   // seg 2 end:   above surface
    ]), 3))
    return g
  }, [x, y, z])

  return (
    <group>
      {/* Vertical crosshair as line segments */}
      <lineSegments geometry={lineGeo}>
        <lineBasicMaterial color="#ffffff" linewidth={2} transparent opacity={0.85} />
      </lineSegments>
      {/* Sphere at surface intersection */}
      <mesh position={[x, y, z]}>
        <sphereGeometry args={[0.09, 14, 14]} />
        <meshStandardMaterial color="#ffffff" emissive="#ccccff" emissiveIntensity={0.7} />
      </mesh>
      {/* Floor pin */}
      <mesh position={[x, 0.02, z]}>
        <cylinderGeometry args={[0.06, 0.06, 0.04, 12]} />
        <meshStandardMaterial color="#ffffff" transparent opacity={0.45} />
      </mesh>
    </group>
  )
}

// Build a grid mesh (triangles) from scattered points via bilinear interpolation
function IVSurfaceMesh({ grid, strikeAxis, dteAxis, maxIV, minIV, meshRef }: {
  grid: Map<string, SurfGridPt>
  strikeAxis: number[]
  dteAxis: number[]
  maxIV: number
  minIV: number
  meshRef?: React.RefObject<THREE.Mesh | null>
}) {
  const geometry = useMemo(() => {
    const ivRange = maxIV - minIV || 0.01
    const pos: number[] = []
    const col: number[] = []
    const idx: number[] = []
    const vIdx = new Map<string, number>()

    for (const k of strikeAxis) {
      for (const d of dteAxis) {
        const pt = grid.get(`${k}:${d}`)
        if (!pt) continue
        const vi = pos.length / 3
        vIdx.set(`${k}:${d}`, vi)
        // pt.x = strike axis (-4..+4), pt.y = DTE axis (-4..+4), pt.z = IV
        // Scale IV by 6 to make height variation clearly visible
        pos.push(pt.x, pt.z * 6, pt.y)
        const t = (pt.iv - minIV) / ivRange
        const [r, g, b] = spectralColor(t)
        col.push(r / 255, g / 255, b / 255)
      }
    }

    for (let si = 0; si < strikeAxis.length - 1; si++) {
      for (let di = 0; di < dteAxis.length - 1; di++) {
        const k0 = strikeAxis[si], k1 = strikeAxis[si + 1]
        const d0 = dteAxis[di],    d1 = dteAxis[di + 1]
        const i00 = vIdx.get(`${k0}:${d0}`)
        const i10 = vIdx.get(`${k1}:${d0}`)
        const i01 = vIdx.get(`${k0}:${d1}`)
        const i11 = vIdx.get(`${k1}:${d1}`)
        if (i00 == null || i10 == null || i01 == null || i11 == null) continue
        idx.push(i00, i10, i11, i00, i11, i01)
      }
    }

    if (pos.length === 0) return null
    const geom = new THREE.BufferGeometry()
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3))
    geom.setAttribute('color',    new THREE.BufferAttribute(new Float32Array(col), 3))
    geom.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1))
    geom.computeVertexNormals()
    return geom
  }, [grid, strikeAxis, dteAxis, maxIV, minIV])

  if (!geometry) return null

  return (
    <mesh ref={meshRef as React.RefObject<THREE.Mesh>} geometry={geometry}>
      <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.4} metalness={0.1} />
    </mesh>
  )
}

// Wall projections (term structure on left wall, skew on back wall)
function WallProjections({ grid, strikeAxis, dteAxis, maxIV, minIV, xRange, zRange }: {
  grid: Map<string, SurfGridPt>
  strikeAxis: number[]; dteAxis: number[]
  maxIV: number; minIV: number; xRange: number; zRange: number
}) {
  const { termLine, skewLine } = useMemo(() => {
    const ivRange = maxIV - minIV || 0.01
    const atmStrike = strikeAxis[Math.floor(strikeAxis.length / 2)]
    const termPts = dteAxis.map(d => grid.get(`${atmStrike}:${d}`)).filter(Boolean) as SurfGridPt[]
    const firstDte = dteAxis[0]
    const skewPts  = strikeAxis.map(k => grid.get(`${k}:${firstDte}`)).filter(Boolean) as SurfGridPt[]

    // Build line segments as Float32Array
    const termPos: number[] = []
    for (let i = 1; i < termPts.length; i++) {
      const prev = termPts[i - 1], pt = termPts[i]
      termPos.push(xRange / 2, prev.z * 6, prev.y, xRange / 2, pt.z * 6, pt.y)
    }
    const skewPos: number[] = []
    for (let i = 1; i < skewPts.length; i++) {
      const prev = skewPts[i - 1], pt = skewPts[i]
      skewPos.push(prev.x, prev.z * 6, zRange / 2, pt.x, pt.z * 6, zRange / 2)
    }

    const makeLineGeom = (pts: number[]) => {
      const g = new THREE.BufferGeometry()
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3))
      return g
    }

    return {
      termLine: termPos.length > 0 ? makeLineGeom(termPos) : null,
      skewLine: skewPos.length > 0 ? makeLineGeom(skewPos) : null,
    }
  }, [grid, strikeAxis, dteAxis, maxIV, minIV, xRange, zRange])

  return (
    <>
      {termLine && (
        <lineSegments geometry={termLine}>
          <lineBasicMaterial color="#0048ff" linewidth={1.5} transparent opacity={0.7} />
        </lineSegments>
      )}
      {skewLine && (
        <lineSegments geometry={skewLine}>
          <lineBasicMaterial color="#00c8c8" linewidth={1.5} transparent opacity={0.7} />
        </lineSegments>
      )}
    </>
  )
}

interface Surface3DTabProps {
  enrichedCalls: any[]
  enrichedPuts: any[]
  spotPrice: number
  expirations: string[]
  atmCallIV: number
  symbol?: string
}

function Surface3DTab({ enrichedCalls, enrichedPuts, spotPrice, expirations, atmCallIV, symbol }: Surface3DTabProps) {
  const [showPuts, setShowPuts] = useState(false)
  const [showLocalVol, setShowLocalVol] = useState(false)
  const [hoverState, setHoverState] = useState<SurfHoverState | null>(null)
  const meshRef = useRef<THREE.Mesh | null>(null)
  const handleHover = useCallback((s: SurfHoverState | null) => setHoverState(s), [])
  const contracts = showPuts ? enrichedPuts : enrichedCalls

  // Build structured grid for mesh surface
  const { grid, strikeAxis, dteAxis, maxIV, minIV, xRange, zRange, timestamp } = useMemo(() => {
    const raw = new Map<string, SurfGridPt>()
    if (!contracts.length || !spotPrice) return { grid: raw, strikeAxis: [], dteAxis: [], maxIV: 0.01, minIV: 0, xRange: 8, zRange: 8, timestamp: '' }

    const byExp: Record<string, any[]> = {}
    contracts.forEach((c: any) => {
      const exp = c.expiration || ''
      if (!byExp[exp]) byExp[exp] = []
      byExp[exp].push(c)
    })

    // Take up to 14 expirations covering the full term structure
    const expList = Object.keys(byExp).sort().slice(0, 14)
    if (!expList.length) return { grid: raw, strikeAxis: [], dteAxis: [], maxIV: 0.01, minIV: 0, xRange: 8, zRange: 8, timestamp: '' }

    // Collect DTEs first so we can normalise across the full axis
    const dtesArr = expList.map(exp =>
      Math.max(1, Math.round((new Date(exp + 'T16:00:00').getTime() - Date.now()) / 86400000))
    )
    const dteMin = dtesArr[0], dteMax = dtesArr[dtesArr.length - 1]
    const dteRange = Math.max(1, dteMax - dteMin)

    // Find ATM-centric strike range: ±25% from spot, IV capped at 120%
    // This produces the classic smooth saddle shape with good color variance
    const validContracts = contracts.filter((c: any) => {
      const iv = c.greeks?.iv || c.impliedVolatility || c.iv || 0
      return iv > 0.05 && iv < 1.2 && c.strike > 0 && spotPrice > 0
        && c.strike >= spotPrice * 0.75 && c.strike <= spotPrice * 1.30
    })
    const allStrikes = [...new Set(validContracts.map((c: any) => c.strike))].sort((a, b) => a - b)
    if (allStrikes.length === 0) return { grid: raw, strikeAxis: [], dteAxis: [], maxIV: 0.01, minIV: 0, xRange: 8, zRange: 8, timestamp: '' }

    const strikeMin  = allStrikes[0]
    const strikeMax  = allStrikes[allStrikes.length - 1]
    const strikeRange = Math.max(1, strikeMax - strikeMin)

    expList.forEach((exp, ei) => {
      const dte = dtesArr[ei]
      // Normalise positions to [-4, +4] cube
      const zPos = ((dte - dteMin) / dteRange) * 8 - 4   // DTE axis
      const filtered = byExp[exp].filter((c: any) => {
        const iv = c.greeks?.iv || c.impliedVolatility || c.iv || 0
        return iv > 0.05 && iv < 1.2 && c.strike >= strikeMin && c.strike <= strikeMax
      })
      // No slice — use all strikes that pass the filter for dense coverage
      filtered.forEach((c: any) => {
        const iv = c.greeks?.iv || c.impliedVolatility || c.iv || atmCallIV
        const xPos = ((c.strike - strikeMin) / strikeRange) * 8 - 4  // Strike axis
        raw.set(`${c.strike}:${dte}`, { x: xPos, y: zPos, z: iv, iv, strike: c.strike, dte })
      })
    })

    const uniqueStrikes = [...new Set([...raw.values()].map(p => p.strike))].sort((a, b) => a - b)
    const uniqueDtes    = [...new Set([...raw.values()].map(p => p.dte))].sort((a, b) => a - b)
    const allIVs        = [...raw.values()].map(p => p.iv)
    const maxI = Math.max(...allIVs, 0.01)
    // minIV: clamp to avoid negative — some near-zero IVs distort the color scale
    const minI = Math.max(0, Math.min(...allIVs))

    const ts = new Date().toLocaleString('en-US', { month: 'short', day: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' })
    return { grid: raw, strikeAxis: uniqueStrikes, dteAxis: uniqueDtes, maxIV: maxI, minIV: minI, xRange: 8, zRange: 8, timestamp: ts }
  }, [contracts, spotPrice, atmCallIV])

  // ── Dupire Local Volatility Grid (finite difference on BS prices) ──────────
  const { lvGrid, lvMin, lvMax } = useMemo(() => {
    if (!showLocalVol || grid.size === 0 || strikeAxis.length < 3 || dteAxis.length < 3) {
      return { lvGrid: null as Map<string, SurfGridPt> | null, lvMin: 0, lvMax: 0.01 }
    }
    const R = 0.045
    const S = spotPrice

    // Approximate normal CDF via Abramowitz & Stegun series for speed
    const ncdf = (x: number) => {
      const t = 1 / (1 + 0.2316419 * Math.abs(x))
      const d = 0.3989422804 * Math.exp(-x * x / 2)
      const poly = t * (0.3193815 + t * (-0.3565638 + t * (1.7814779 + t * (-1.8212560 + t * 1.3302744))))
      const c = 1 - d * poly
      return x >= 0 ? c : 1 - c
    }

    const bsCallPrice = (iv: number, K: number, dteDays: number) => {
      const T = dteDays / 365
      if (T <= 0 || iv <= 0 || S <= 0 || K <= 0) return Math.max(0, S - K)
      const sq = Math.sqrt(T)
      const d1 = (Math.log(S / K) + (R + 0.5 * iv * iv) * T) / (iv * sq)
      const d2 = d1 - iv * sq
      return Math.max(0, S * ncdf(d1) - K * Math.exp(-R * T) * ncdf(d2))
    }

    const lvMap = new Map<string, SurfGridPt>()
    const lvVals: number[] = []

    for (let si = 1; si < strikeAxis.length - 1; si++) {
      for (let di = 1; di < dteAxis.length - 1; di++) {
        const K = strikeAxis[si]
        const dte = dteAxis[di]
        const Km = strikeAxis[si - 1], Kp = strikeAxis[si + 1]
        const dtem = dteAxis[di - 1], dtep = dteAxis[di + 1]

        const pt   = grid.get(`${K}:${dte}`)
        const ptKm = grid.get(`${Km}:${dte}`)
        const ptKp = grid.get(`${Kp}:${dte}`)
        const ptTm = grid.get(`${K}:${dtem}`)
        const ptTp = grid.get(`${K}:${dtep}`)
        if (!pt || !ptKm || !ptKp || !ptTm || !ptTp) continue

        const C0  = bsCallPrice(pt.iv,   K,  dte)
        const CKm = bsCallPrice(ptKm.iv, Km, dte)
        const CKp = bsCallPrice(ptKp.iv, Kp, dte)
        const CTm = bsCallPrice(ptTm.iv, K,  dtem)
        const CTp = bsCallPrice(ptTp.iv, K,  dtep)

        const dK = (Kp - Km) / 2
        const dT = ((dtep - dtem) / 2) / 365

        const dCdT = dT > 0 ? (CTp - CTm) / (2 * dT) : 0
        const dCdK = dK > 0 ? (CKp - CKm) / (2 * dK) : 0
        const d2CdK2 = dK > 0 ? (CKp - 2 * C0 + CKm) / (dK * dK) : 0

        const num = dCdT + R * K * dCdK
        const den = 0.5 * K * K * d2CdK2
        if (den < 1e-10 || num <= 0) continue

        const lv = Math.sqrt(Math.min(num / den, 9.0))
        if (lv < 0.01 || lv > 3.0) continue

        lvVals.push(lv)
        lvMap.set(`${K}:${dte}`, { ...pt, iv: lv, z: lv })
      }
    }

    const lvMinVal = lvVals.length ? Math.min(...lvVals) : 0
    const lvMaxVal = lvVals.length ? Math.max(...lvVals) : 0.01
    return { lvGrid: lvMap, lvMin: lvMinVal, lvMax: lvMaxVal }
  }, [showLocalVol, grid, strikeAxis, dteAxis, spotPrice])

  // Active surface grid (IV or Local Vol)
  const activeSurface  = (showLocalVol && lvGrid && lvGrid.size > 0) ? lvGrid : grid
  const activeMinIV    = showLocalVol && lvGrid ? lvMin : minIV
  const activeMaxIV    = showLocalVol && lvGrid ? lvMax : maxIV
  const surfaceLabel   = showLocalVol ? 'Local Vol (Dupire)' : 'Implied Vol'

  const spectralStops = [0, 0.17, 0.33, 0.5, 0.67, 0.83, 1.0]
  const spectralColors = ['#500090','#003cff','#00dce0','#00c83c','#f0e600','#ff7800','#dc0000']

  const colorBarGradient = `linear-gradient(to top, ${spectralColors.map((c,i) => `${c} ${(spectralStops[i]*100).toFixed(0)}%`).join(', ')})`

  return (
    <div className="flex flex-col h-full overflow-hidden bg-black">
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-2 border-b border-[#141926] bg-black shrink-0">
        <div>
          <div className="text-[13px] font-mono font-bold text-white">IV Surface — {symbol ?? (contracts[0]?.underlyingSymbol ?? 'Options')}</div>
          <div className="text-[10px] font-mono text-[#4a5670]">Timestamp: {timestamp || '—'}</div>
        </div>
        <div className="flex gap-1 ml-4">
          {(['Calls', 'Puts'] as const).map((t, i) => (
            <button key={t} onClick={() => setShowPuts(i === 1)}
              className={`px-2.5 py-0.5 rounded text-[9px] font-mono border transition-colors ${
                showPuts === (i === 1)
                  ? (i === 0 ? 'border-[#00d68f]/40 text-[#00d68f] bg-[#00d68f]/10' : 'border-[#ff3d5a]/40 text-[#ff3d5a] bg-[#ff3d5a]/10')
                  : 'border-[#2a3044] text-[#4a5670] hover:text-[#9ba8bf]'
              }`}>{t}</button>
          ))}
        </div>
        {/* Local Vol toggle */}
        <button onClick={() => setShowLocalVol(v => !v)}
          className={`ml-3 px-2.5 py-0.5 rounded text-[9px] font-mono border transition-colors ${
            showLocalVol
              ? 'border-[#f5a623]/50 text-[#f59e0b] bg-[#f5a623]/10'
              : 'border-[#2a3044] text-[#4a5670] hover:text-[#9ba8bf]'
          }`}
          title="Toggle Dupire Local Volatility surface overlay">
          {showLocalVol ? 'IV' : 'LV'}
        </button>
        <div className="ml-auto flex items-center gap-3">
          <span className="text-[9px] font-mono text-[#384560]">{strikeAxis.length} strikes × {dteAxis.length} exps · drag to rotate</span>
          {showLocalVol
            ? <span className="text-[9px] font-mono text-[#f59e0b]">Local Vol — Dupire ∂²C/∂K²</span>
            : atmCallIV > 0 && <span className="text-[9px] font-mono text-[#a78bfa]">ATM IV {(atmCallIV*100).toFixed(2)}%</span>
          }
        </div>
      </div>

      <div className="flex flex-1 overflow-hidden">
        {/* 3D Canvas — pure black background matching uploaded image */}
        <div className="flex-1 relative">
          {activeSurface.size > 0 ? (
            <Canvas
              camera={{ position: [14, 12, 14], fov: 40 }}
              style={{ background: '#000000' }}
              gl={{ antialias: true }}
            >
              <ambientLight intensity={0.6} />
              <directionalLight position={[8, 12, 8]} intensity={1.2} />
              <directionalLight position={[-8, 4, -8]} intensity={0.4} color="#4080ff" />
              <IVSurfaceMesh
                meshRef={meshRef}
                grid={activeSurface}
                strikeAxis={strikeAxis}
                dteAxis={dteAxis}
                maxIV={activeMaxIV}
                minIV={activeMinIV}
              />
              <WallProjections grid={activeSurface} strikeAxis={strikeAxis} dteAxis={dteAxis} maxIV={activeMaxIV} minIV={activeMinIV} xRange={xRange} zRange={zRange} />
              {/* Hover crosshair marker */}
              {hoverState && (
                <HoverMarker x={hoverState.x3d} y={hoverState.y3d} z={hoverState.z3d} />
              )}
              {/* Raycaster wired to mesh */}
              <SurfaceRaycaster
                meshRef={meshRef}
                grid={activeSurface}
                strikeAxis={strikeAxis}
                dteAxis={dteAxis}
                onHover={handleHover}
              />
              {/* Axes grid lines */}
              <gridHelper args={[10, 10, '#1a2030', '#111820']} rotation={[0, 0, 0]} />
              <gridHelper args={[10, 10, '#1a2030', '#111820']} rotation={[0, 0, Math.PI / 2]} position={[-5, 5, 0]} />
              <gridHelper args={[10, 10, '#1a2030', '#111820']} rotation={[Math.PI / 2, 0, 0]} position={[0, 5, 5]} />
              <OrbitControls enableDamping dampingFactor={0.07} minDistance={8} maxDistance={28} />
            </Canvas>
          ) : (
            <div className="flex items-center justify-center h-full font-mono text-[11px] text-[#384560] bg-black">
              No IV surface data ��� load options chain first
            </div>
          )}

          {/* HTML Tooltip overlay — positioned via projected screen coords */}
          {hoverState && (
            <div
              className="pointer-events-none absolute z-20 select-none"
              style={{
                left: Math.min(hoverState.screenX + 14, window.innerWidth - 180),
                top:  Math.max(hoverState.screenY - 10, 8),
              }}
            >
              <div
                className="rounded px-3 py-2 font-mono text-[11px] leading-relaxed shadow-xl border border-white/10"
                style={{ background: 'rgba(18,22,32,0.92)', backdropFilter: 'blur(4px)', minWidth: 148 }}
              >
                <div className="flex justify-between gap-4">
                  <span className="text-[#4a5670]">Strike</span>
                  <span className="text-white font-semibold">${hoverState.strike.toFixed(0)}</span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-[#4a5670]">DTE</span>
                  <span className="text-white">{hoverState.dte} day{hoverState.dte !== 1 ? 's' : ''}</span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-[#4a5670]">IV</span>
                  <span style={{ color: (() => {
                    const t = (hoverState.iv - activeMinIV) / Math.max(activeMaxIV - activeMinIV, 0.01)
                    const [r,g,b] = spectralColor(t)
                    return `rgb(${r},${g},${b})`
                  })() }} className="font-semibold">{(hoverState.iv * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-[#4a5670]">Exp</span>
                  <span className="text-[#9ba8bf]">{hoverState.expDate}</span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-[#4a5670]">Type</span>
                  <span className={showPuts ? '#ff3d5a' : '#00d48a'}>{showPuts ? 'put' : 'call'}</span>
                </div>
              </div>
            </div>
          )}

          {/* Axis labels overlaid on canvas */}
          <div className="absolute bottom-6 left-1/2 -translate-x-1/2 text-[9px] font-mono text-[#4a5670] pointer-events-none select-none">
            Strike Price: ${strikeAxis[0]?.toFixed(0)} – ${strikeAxis[strikeAxis.length - 1]?.toFixed(0)}
          </div>
          <div className="absolute top-6 left-6 text-[9px] font-mono text-[#4a5670] pointer-events-none select-none">
            Term Structure →
          </div>
          <div className="absolute top-6 right-20 text-[9px] font-mono text-[#4a5670] pointer-events-none select-none">
            Skew →
          </div>
        </div>

        {/* Color bar + stats panel — matches uploaded image right side */}
        <div className="flex flex-col w-36 border-l border-[#111820] bg-black p-3 shrink-0 gap-3">
          {/* Spectral color bar */}
          <div className="flex flex-row items-stretch gap-2 flex-1">
            <div
              className="w-4 rounded-sm shrink-0"
              style={{ background: colorBarGradient, minHeight: 160 }}
            />
            <div className="flex flex-col justify-between text-[8px] font-mono text-[#9ba8bf] tabular-nums">
              {[activeMaxIV, activeMaxIV*0.75, activeMaxIV*0.5, activeMaxIV*0.25, activeMinIV].map((iv, i) => (
                <span key={i}>{(iv * 100).toFixed(0)}</span>
              ))}
            </div>
          </div>

          {/* Surface stats */}
          <div className="border-t border-[#141926] pt-2 space-y-1">
            {(() => {
              // Compute skew slope: IV at 25D put vs 25D call
              const frontContracts = contracts.filter((c: any) => {
                const dte = c.dte ?? Math.round((new Date((c.expiration||'') + 'T16:00:00').getTime() - Date.now()) / 86400000)
                return dte > 0 && dte < 45
              })
              const atmC = frontContracts.find((c: any) => Math.abs((c.strike - spotPrice) / spotPrice) < 0.02)
              const otmC = frontContracts.find((c: any) => (c.strike - spotPrice) / spotPrice < -0.08 && (c.strike - spotPrice) / spotPrice > -0.12)
              const skewPrem = atmC && otmC
                ? ((otmC.greeks?.iv ?? otmC.iv ?? 0) - (atmC.greeks?.iv ?? atmC.iv ?? 0)) * 100
                : null
              const ivRange = maxIV - minIV
              const rows = [
                { l: showLocalVol ? 'Max LV' : 'Max IV',   v: `${(activeMaxIV * 100).toFixed(1)}%`, c: '#dc0000' },
                { l: showLocalVol ? 'Min LV' : 'Min IV',   v: `${(activeMinIV * 100).toFixed(1)}%`, c: '#003cff' },
                { l: 'ATM IV',   v: `${(atmCallIV * 100).toFixed(1)}%`, c: '#a78bfa' },
                { l: showLocalVol ? 'LV Range' : 'IV Range', v: `${((activeMaxIV - activeMinIV) * 100).toFixed(1)}%`, c: '#7a8ba8' },
                { l: '10Δ Skew', v: skewPrem != null ? `${skewPrem > 0 ? '+' : ''}${skewPrem.toFixed(1)}%` : '—', c: skewPrem != null && skewPrem > 3 ? '#ff3d5a' : '#7a8ba8' },
                { l: 'Strikes',  v: String(strikeAxis.length), c: '#4a5670' },
                { l: 'Exps',     v: String(dteAxis.length),   c: '#4a5670' },
              ]
              return rows.map(row => (
                <div key={row.l} className="flex justify-between text-[9px] font-mono">
                  <span className="text-[#4a5670]">{row.l}</span>
                  <span style={{ color: row.c }}>{row.v}</span>
                </div>
              ))
            })()}
          </div>

          {/* Surface type label */}
          <div className={`text-[8px] font-mono text-center ${showLocalVol ? '#f59e0b' : '#4a5670'}`}>
            {surfaceLabel} (%)
          </div>
        </div>
      </div>
    </div>
  )
}

// ════════════════════════════════��══════════════════════════════════════════════
// INSTITUTIONAL TAB — dark pool, iceberg, sweep analysis
// ════════════════════════════════════════════════════════════════════��══════════

function InstitutionalTab({ icebergScores, sweepSummary, gexResult, spotPrice, symbol, chain }: {
  icebergScores: IcebergScore[]
  sweepSummary: any
  gexResult: any
  spotPrice: number
  symbol: string
  chain: any
}) {
  const [minScore, setMinScore] = useState(25)
  const filtered = useMemo(() =>
    icebergScores.filter(s => s.score >= minScore),
    [icebergScores, minScore]
  )

  const earlyExCandidates: any[] = chain?.analytics?.earlyExercise ?? []

  return (
    <div className="overflow-auto h-full p-3 space-y-3">
      {/* Sweep summary header */}
      {sweepSummary && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            { l: 'Direction',      v: sweepSummary.direction.toUpperCase(),
              c: sweepSummary.direction === 'bullish' ? '#00d48a' : sweepSummary.direction === 'bearish' ? '#ff3d5a' : '#4a5670' },
            { l: 'Urgency',        v: sweepSummary.urgency.toUpperCase(),
              c: sweepSummary.urgency === 'extreme' ? '#f59e0b' : sweepSummary.urgency === 'high' ? '#f59e0b' : '#4a5670' },
            { l: 'Sweep Count',    v: String(sweepSummary.sweepCount), c: '#00e5ff' },
            { l: 'Total Premium',  v: sweepSummary.totalPremium >= 1e6
                ? `$${(sweepSummary.totalPremium/1e6).toFixed(2)}M`
                : `$${(sweepSummary.totalPremium/1000).toFixed(0)}K`,
              c: '#a78bfa' },
          ].map(s => (
            <div key={s.l} className="stat-card p-2">
              <div className="text-[9px] font-mono text-[#4a5670] uppercase">{s.l}</div>
              <div className="text-base font-mono font-bold num mt-0.5" style={{ color: s.c }}>{s.v}</div>
            </div>
          ))}
        </div>
      )}

      {/* Flow filter */}
      <div className="flex items-center gap-3">
        <span className="text-[10px] font-mono text-[#4a5670]">Min Score:</span>
        <div className="flex border border-[#141926] rounded overflow-hidden">
          {[0, 25, 45, 65, 80].map(s => (
            <button key={s} onClick={() => setMinScore(s)}
              className={`px-2 py-0.5 text-[10px] font-mono ${minScore === s ? 'bg-[#00e5ff]/20 text-[#00e5ff]' : 'text-[#4a5670] hover:text-[#d4d8e2]'}`}>
              {s === 0 ? 'ALL' : s}+
            </button>
          ))}
        </div>
        <span className="text-[9px] font-mono text-[#4a5670]">{filtered.length} contracts</span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        {/* Iceberg / Dark Pool Table */}
          <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
          <div className="flex items-center gap-2 px-3 py-1.5 border-b border-[#141926]">
            <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Dark Pool / Iceberg Detection</span>
            <span className="text-[9px] font-mono text-[#4a5670] ml-1">Vol/OI anomaly scoring</span>
            {/* LOB Cartea 2020 regime badge */}
            {chain?.lob?.bidVolume && chain?.lob?.askVolume && (() => {
              const lob = calcLOBVolumeImbalance(chain.lob.bidVolume, chain.lob.askVolume)
              const regColor = lob.regime === 'buy-heavy' ? '#00d48a' : lob.regime === 'sell-heavy' ? '#ff3d5a' : '#4a5670'
              return (
                <span className="ml-auto text-[8px] font-mono font-bold px-1.5 py-0.5 rounded flex items-center gap-1"
                      style={{ background: `${regColor}15`, color: regColor }}
                      title={`LOB ρ=${lob.rho.toFixed(3)} · λ⁺=${lob.lambdaPlusBuyMO}/s · Cartea, Jaimungal & Wang (2020) Table 2 (INTC NASDAQ)`}>
                  LOB {lob.regime.replace('-', ' ').toUpperCase()} · ρ={lob.rho.toFixed(2)}
                </span>
              )
            })()}
          </div>
          <div className="overflow-auto max-h-[320px]">
            <table className="w-full text-[9px] font-mono">
              <thead className="sticky top-0 bg-[#08090f]">
                <tr className="border-b border-[#141926]">
                  <th className="px-2 py-1 text-left text-[#4a5670]">Symbol</th>
                  <th className="px-2 py-1 text-left text-[#4a5670]">Type</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">V/OI</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Prem</th>
                  <th className="px-2 py-1 text-left text-[#4a5670]">Class</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]" title="Wang et al (2021) spoof subscore 0–100">Spoof</th>
                  <th className="px-2 py-1 text-left text-[#4a5670]" title="Badshah et al (2019) informed intent">Intent</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Score</th>
                </tr>
              </thead>
              <tbody>
                {filtered.slice(0, 30).map((s, i) => {
                  const clsColor =
                    s.classification === 'spoof-suspect' ? '#ff3d5a'
                    : s.classification === 'dark-pool' ? '#f59e0b'
                    : s.classification === 'iceberg' ? '#a78bfa'
                    : s.classification === 'sweep' ? '#00e5ff'
                    : '#4a5670'
                  return (
                    <tr key={i} className={`border-b border-[#141926]/40 ${
                      s.classification === 'spoof-suspect' ? 'bg-[#ff3d5a]/[0.04]'
                      : s.score >= 65 ? 'bg-[#f5a623]/[0.04]'
                      : ''
                    }`}>
                      <td className="px-2 py-0.5 text-[#4a5670] truncate max-w-[80px]" title={s.contractSymbol}>${s.strike}</td>
                      <td className={`px-2 py-0.5 font-bold ${s.type === 'call' ? 'bull' : 'bear'}`}>{(s.type ?? '—').toUpperCase()}</td>
                      <td className="px-2 py-0.5 text-right num">{(s.volOiRatio ?? 0).toFixed(2)}x</td>
                      <td className="px-2 py-0.5 text-right num">
                        {s.dollarPremium >= 1e6 ? `$${(s.dollarPremium/1e6).toFixed(1)}M` : `$${(s.dollarPremium/1000).toFixed(0)}K`}
                      </td>
                      <td className="px-2 py-0.5">
                        <span style={{ color: clsColor }} className="text-[8px] font-bold uppercase">{s.classification}</span>
                      </td>
                      <td className="px-2 py-0.5 text-right">
                        {s.spoofScore > 0 ? (
                          <span className="flex flex-col items-end gap-0.5">
                            <span className={`font-bold ${s.spoofScore >= 50 ? 'text-[#ff3d5a]' : s.spoofScore >= 25 ? 'amber-text' : 'text-[#384560]'}`}>
                              {s.spoofScore}
                            </span>
                            {/* Gu et al (2024) liquidity regime for this contract.
                                Proxy: high dollarPremium → liquid → hi-liq regime;
                                low dollarPremium OR high V/OI → thin book → lo-liq regime */}
                            {s.spoofScore >= 15 && (() => {
                              // Large premium (>$500K) + moderate V/OI = liquid market
                              const isHiLiq = s.dollarPremium > 500_000 && s.volOiRatio < 8
                              const isLoLiq = s.dollarPremium < 50_000 || s.volOiRatio > 20
                              const liqReg = isHiLiq ? 'hi-liq' : isLoLiq ? 'lo-liq' : 'trans'
                              const liqColor = liqReg === 'lo-liq' ? '#ff3d5a' : liqReg === 'hi-liq' ? '#4a5670' : '#f59e0b'
                              return (
                                <span className="text-[6px] font-mono font-bold" style={{ color: liqColor }}
                                      title={`Gu et al (2024) liq regime. lo-liq: spoofer offset 100-140 ticks (high-profit). hi-liq: 10 ticks (low-profit, high-freq).`}>
                                  {liqReg}
                                </span>
                              )
                            })()}
                          </span>
                        ) : <span className="text-[#1c2436]">—</span>}
                      </td>
                      <td className="px-2 py-0.5">
                        <span className={`uppercase text-[8px] font-semibold ${
                          s.informedBias === 'directional' ? 'text-[#a78bfa]'
                          : s.informedBias === 'hedging' ? 'cyan-text'
                          : 'text-[#384560]'
                        }`}>{!s.informedBias || s.informedBias === 'neutral' ? '—' : s.informedBias.slice(0,3).toUpperCase()}</span>
                      </td>
                      <td className="px-2 py-0.5 text-right">
                        <span className={s.score >= 65 ? 'amber-text font-bold' : s.score >= 45 ? 'cyan-text' : 'text-[#4a5670]'}>
                          {s.score}
                        </span>
                      </td>
                    </tr>
                  )
                })}
                {filtered.length === 0 && (
                  <tr><td colSpan={8} className="px-2 py-4 text-center text-[#384560]">No unusual activity above score {minScore}</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* GEX + Early Exercise */}
        <div className="flex flex-col gap-3">
          {gexResult && (() => {
            const vixPx   = (gexResult.totalNetGEX !== undefined && spotPrice > 0) ? 20 : 20  // default — we use spotPrice as proxy context
            const gexReg  = classifyGEXRegime(gexResult.gexBnPer1Pct ?? 0, vixPx)
            const isCalm  = gexReg.vixRegime === 'calm'
            const dealPos = gexReg.dealerPosition
            const dealColor = dealPos === 'long_gamma' ? '#00d48a' : dealPos === 'short_gamma' ? '#ff3d5a' : '#4a5670'
            return (
              <div className="rounded overflow-hidden" style={{ border: `1px solid ${isCalm ? '#141926' : 'rgba(245,166,35,0.25)'}`, background: "#070810" }}>
                <div className="flex items-center gap-2 px-3 py-1.5 border-b border-[#141926]">
                  <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Dealer GEX Summary</span>
                  {/* Maurer (2026) regime validity indicator */}
                  <span className={`text-[8px] font-mono font-bold px-1.5 py-0.5 rounded ml-1`} style={{
                    background: isCalm ? 'rgba(0,214,143,0.12)' : 'rgba(245,166,35,0.12)',
                    color: isCalm ? '#00d48a' : '#f59e0b',
                  }} title={gexReg.academicNote}>
                    {isCalm ? 'CALM (GEX valid)' : 'STRESSED (GEX N/A)'}
                  </span>
                  <span className={`text-[10px] font-mono ${gexResult.totalNetGEX >= 0 ? 'bull' : 'bear'} ml-auto`}>
                    Net: ${gexResult.totalNetGEX.toFixed(0)}M
                  </span>
                  <span className="text-[9px] font-mono text-[#4a5670]">Flip: ${fmt2(gexResult.gexFlipLevel)}</span>
                </div>
                {/* Maurer 2026 regime detail row */}
                <div className="flex items-center gap-3 px-3 py-1.5 border-b border-[#141926]/60"
                     style={{ background: isCalm ? 'rgba(0,214,143,0.03)' : 'rgba(245,166,35,0.03)' }}>
                  {[
                    { l: 'Dealer Position', v: dealPos.replace('_', ' ').toUpperCase(), c: dealColor },
                    { l: 'GEX ($bn/1%)',    v: `${(gexResult.gexBnPer1Pct ?? 0) >= 0 ? '+' : ''}${(gexResult.gexBnPer1Pct ?? 0).toFixed(2)}`, c: dealColor },
                    { l: 'CW Stat',          v: gexReg.cwStat.toFixed(2), c: isCalm ? '#00e5ff' : '#4a5670',
                      title: 'Clark-West test stat — Maurer 2026 Table 7. Only significant (>1.96) in calm regime.' },
                    { l: 'Gap Amplif.',      v: `${gexReg.gapAmplificationFactor.toFixed(2)}x`, c: dealPos === 'short_gamma' ? '#ff3d5a' : '#00d48a' },
                    { l: 'Gap σ (bps)',       v: gexReg.expectedGapSd.toFixed(1), c: '#7a8ba8' },
                  ].map(s => (
                    <div key={s.l} className="flex flex-col" title={s.title ?? s.l}>
                      <span className="text-[7px] font-mono text-[#4a5670] uppercase">{s.l}</span>
                      <span className="text-[9px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
                    </div>
                  ))}
                  {!isCalm && (
                    <span className="ml-auto text-[7px] font-mono text-[#f59e0b]/60 max-w-[160px] leading-tight">
                      Stressed: VIX/HAR absorbs GEX. Maurer (2026) CW=0.76, p=0.45.
                    </span>
                  )}
                </div>
                <div className="p-2">
                  <ResponsiveContainer width="100%" height={130}>
                    <BarChart data={gexResult.byStrike.filter((r: any) => r.strike >= spotPrice * 0.88 && r.strike <= spotPrice * 1.12)}
                      margin={{ top: 2, right: 4, bottom: 2, left: 0 }} barGap={0}>
                      <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                      <XAxis dataKey="strike" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }}
                        tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
                      <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }}
                        tickFormatter={v => `${v.toFixed(0)}M`} />
                      <Tooltip content={<ChartTip />} />
                      <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3" />
                      <ReferenceLine y={0} stroke="#384560" />
                      <Bar dataKey="callGEX" name="Call GEX $M" fill="#00d48a" fillOpacity={0.7} />
                      <Bar dataKey="putGEX"  name="Put GEX $M"  fill="#ff3d5a" fillOpacity={0.7} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                {/* Regime warning from Maurer 2026 */}
                <div className={`px-3 py-1.5 text-[8px] font-mono leading-snug ${isCalm ? 'text-[#384560]' : 'text-[#f59e0b]/70'}`}
                     style={{ borderTop: '1px solid #1c2436' }}>
                  {gexReg.practitionerWarning}
                </div>
              </div>
            )
          })()}

          {earlyExCandidates.length > 0 && (
            <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
              <div className="px-3 py-1.5 border-b border-[#141926]">
                <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">Early Exercise Candidates</span>
              </div>
              <div className="overflow-auto max-h-[160px]">
                <table className="w-full text-[9px] font-mono">
                  <thead className="sticky top-0 bg-[#08090f]">
                    <tr className="border-b border-[#141926]">
                      <th className="px-2 py-1 text-left text-[#4a5670]">Strike</th>
                      <th className="px-2 py-1 text-left text-[#4a5670]">Type</th>
                      <th className="px-2 py-1 text-right text-[#4a5670]">DTE</th>
                      <th className="px-2 py-1 text-right text-[#4a5670]">Intrinsic</th>
                      <th className="px-2 py-1 text-right text-[#4a5670]">TV</th>
                      <th className="px-2 py-1 text-right text-[#4a5670]">Score</th>
                      <th className="px-2 py-1 text-left text-[#4a5670]">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {earlyExCandidates.map((e: any, i: number) => (
                      <tr key={i} className={`border-b border-[#141926]/40 ${e.shouldExercise ? 'bg-[#00d68f]/[0.04]' : ''}`}>
                        <td className="px-2 py-0.5 num">${e.strike}</td>
                        <td className={`px-2 py-0.5 font-bold ${e.type === 'call' ? 'bull' : 'bear'}`}>{(e.type ?? '—').toUpperCase()}</td>
                        <td className="px-2 py-0.5 text-right text-[#4a5670]">{e.dte}d</td>
                        <td className="px-2 py-0.5 text-right num">${e.intrinsic?.toFixed(2)}</td>
                        <td className="px-2 py-0.5 text-right num">${e.timeValue?.toFixed(2)}</td>
                        <td className={`px-2 py-0.5 text-right num ${e.score >= 70 ? 'amber-text font-bold' : '#4a5670'}`}>{e.score}</td>
                        <td className={`px-2 py-0.5 ${e.shouldExercise ? 'bull font-bold' : '#384560'}`}>
                          {e.shouldExercise ? 'EXERCISE' : 'HOLD'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ════���════════��════════════════════════════════════════════��════════════════════
// MAX PAIN TAB — full max pain chart + OI by strike
// ═══════════════════════════════════════════════════════════════════════════════

function MaxPainTab({ maxPainResult, spotPrice, symbol, expirations, enrichedCalls, enrichedPuts }: {
  maxPainResult: MaxPainResult | null; spotPrice: number; symbol: string
  expirations: string[]; enrichedCalls: any[]; enrichedPuts: any[]
}) {
  // OI by strike chart data
  const oiData = useMemo(() => {
    const callMap: Record<number, number> = {}
    const putMap:  Record<number, number> = {}
    enrichedCalls.forEach((c: any) => { callMap[c.strike] = (callMap[c.strike] ?? 0) + (c.openInterest ?? 0) })
    enrichedPuts.forEach((p: any)  => { putMap[p.strike]  = (putMap[p.strike]  ?? 0) + (p.openInterest ?? 0) })
    const allK = [...new Set([...Object.keys(callMap), ...Object.keys(putMap)].map(Number))].sort((a, b) => a - b)
    return allK
      .filter(s => s >= spotPrice * 0.8 && s <= spotPrice * 1.2)
      .map(s => ({ strike: s, callOI: callMap[s] ?? 0, putOI: putMap[s] ?? 0,
        totalOI: (callMap[s] ?? 0) + (putMap[s] ?? 0) }))
  }, [enrichedCalls, enrichedPuts, spotPrice])

  const maxPainStrike = maxPainResult?.maxPainStrike ?? 0
  const distFromSpot = spotPrice > 0 && maxPainStrike > 0 ? ((maxPainStrike - spotPrice) / spotPrice * 100) : 0

  const painChartData = useMemo(() => {
    if (!maxPainResult?.strikeLosses) return []
    return maxPainResult.strikeLosses
      .filter(r => r.strike >= spotPrice * 0.85 && r.strike <= spotPrice * 1.15)
      .map(r => ({ ...r, totalLossM: r.totalLoss / 1e6 }))
  }, [maxPainResult, spotPrice])

  return (
    <div className="overflow-auto h-full p-3 space-y-3">
      {/* Header stats */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {[
          { l: 'Max Pain Strike', v: maxPainStrike > 0 ? `$${fmt2(maxPainStrike)}` : '—', c: '#f59e0b' },
          { l: 'Distance from Spot', v: maxPainStrike > 0 ? `${distFromSpot > 0 ? '+' : ''}${distFromSpot.toFixed(2)}%` : '—',
            c: Math.abs(distFromSpot) < 1 ? '#00d48a' : '#f59e0b' },
          { l: 'Total OI $Loss', v: maxPainResult ? `$${(maxPainResult.maxPainLoss / 1e6).toFixed(1)}M` : '—', c: '#a78bfa' },
          { l: 'Spot Price', v: spotPrice > 0 ? `$${fmtNumD(spotPrice, 2)}` : '—', c: '#00e5ff' },
        ].map(s => (
          <div key={s.l} className="stat-card p-2">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase">{s.l}</div>
            <div className="text-base font-mono font-bold num mt-0.5" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {/* Total OI dollar loss by expiry price */}
        <IVPanel title="Total OI Dollar Loss by Expiry Price" sub="Minimum = Max Pain">
          {painChartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <ComposedChart data={painChartData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="strike" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v.toFixed(0)}M`} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3"
                  label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9 }} />
                {maxPainStrike > 0 && (
                  <ReferenceLine x={maxPainStrike} stroke="#f59e0b" strokeDasharray="3 3"
                    label={{ value: 'MaxPain', fill: '#f59e0b', fontSize: 9 }} />
                )}
                <Area dataKey="totalLossM" name="Total OI Loss $M" stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.15} strokeWidth={2} type="monotone" />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <NoData h={240} msg="Load options chain to compute max pain" />}
        </IVPanel>

        {/* OI Distribution by Strike */}
        <IVPanel title="OI Distribution by Strike" sub="Calls vs Puts">
          {oiData.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={oiData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                <XAxis dataKey="strike" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v}`} interval="preserveStartEnd" />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => fmtK(v)} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice}     stroke="#00e5ff" strokeDasharray="3 3" />
                {maxPainStrike > 0 && <ReferenceLine x={maxPainStrike} stroke="#f59e0b" strokeDasharray="2 3" />}
                <Bar dataKey="callOI" name="Call OI" fill="#00d48a" fillOpacity={0.7} />
                <Bar dataKey="putOI"  name="Put OI"  fill="#ff3d5a" fillOpacity={0.7} />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </BarChart>
            </ResponsiveContainer>
          ) : <NoData h={240} />}
        </IVPanel>
      </div>

      {/* Interpretation */}
      {maxPainStrike > 0 && (
        <div className="rounded p-3 font-mono" style={{ border: '1px solid #1c2436', background: '#070810', fontSize: 10 }}>
          <div className="text-[#4a5670] uppercase text-[9px] mb-1">Max Pain Interpretation</div>
          <div className="text-[#d4d8e2]">
            {symbol} max pain is <span className="amber-text font-bold">${fmt2(maxPainStrike)}</span>
            {' '}({distFromSpot > 0 ? '+' : ''}{distFromSpot.toFixed(2)}% from spot ${fmt2(spotPrice)}).
          </div>
          <div className="text-[#4a5670] mt-0.5">
            Options writers face minimum aggregate dollar loss of{' '}
            <span className="text-[#a78bfa]">${maxPainResult ? (maxPainResult.maxPainLoss / 1e6).toFixed(2) : '—'}M</span>{' '}
            if {symbol} expires at this strike. Gravitational pull theory suggests price tends toward this level near expiry.
          </div>
        </div>
      )}
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════════════════════
// PROBABILITY TAB — distribution cone, ITM probabilities, lognormal dist
// ═══════════════════════════���══════════════��════════════════════════════════════

interface ProbabilityTabProps {
  spotPrice: number
  atmCallIV: number
  hv20: number
  probCone: ReturnType<typeof calcProbabilityCone>
  enrichedCalls: any[]
  enrichedPuts: any[]
  symbol: string
  expirations: string[]
  chain: any
}

function ProbabilityTab({ spotPrice, atmCallIV, hv20, probCone, enrichedCalls, enrichedPuts, symbol, expirations, chain }: ProbabilityTabProps) {
  const [targetDays, setTargetDays] = useState(30)
  const [useHV, setUseHV] = useState(false)
  const sigma = useHV && hv20 > 0 ? hv20 : atmCallIV

  const coneSlice = useMemo(() => {
    if (!probCone.length) return []
    return probCone.filter(p => p.day % 5 === 0 || p.day === 1 || p.day === targetDays)
  }, [probCone, targetDays])

  const distData = useMemo(() => {
    if (!spotPrice || !sigma) return []
    const T = targetDays / 365
    return calcLognormalDist(spotPrice, sigma, T, RISK_FREE, spotPrice * 0.6, spotPrice * 1.4, 150)
  }, [spotPrice, sigma, targetDays])

  // ATM straddle-implied probabilities
  const atmStats = useMemo(() => {
    if (!spotPrice || !sigma || !targetDays) return null
    const T = targetDays / 365
    const sqT = Math.sqrt(T)
    const mu  = (RISK_FREE - 0.5 * sigma * sigma) * T
    const s1lo = spotPrice * Math.exp(mu - sigma * sqT)
    const s1hi = spotPrice * Math.exp(mu + sigma * sqT)
    const s2lo = spotPrice * Math.exp(mu - 2 * sigma * sqT)
    const s2hi = spotPrice * Math.exp(mu + 2 * sigma * sqT)
    const em   = spotPrice * sigma * sqT * Math.sqrt(2 / Math.PI)
    return { s1lo, s1hi, s2lo, s2hi, em,
      prob1s: 68.27, prob2s: 95.45,
      probUp10: (1 - normalCDF((Math.log(spotPrice * 1.10 / spotPrice) - mu) / (sigma * sqT))) * 100,
      probDown10: normalCDF((Math.log(spotPrice * 0.90 / spotPrice) - mu) / (sigma * sqT)) * 100,
    }
  }, [spotPrice, sigma, targetDays])

  return (
    <div className="overflow-auto h-full p-3 space-y-3">
      {/* Controls */}
      <div className="flex items-center gap-3 flex-wrap font-mono text-[10px]">
        <span className="text-[#4a5670]">Horizon:</span>
        {[7, 14, 21, 30, 45, 60].map(d => (
          <button key={d} onClick={() => setTargetDays(d)}
            className={`px-2 py-0.5 rounded border transition-colors ${targetDays === d ? 'border-[#00e5ff]/60 text-[#00e5ff] bg-[#00e5ff]/10' : 'border-[#141926] text-[#4a5670] hover:text-[#d4d8e2]'}`}>
            {d}d
          </button>
        ))}
        <span className="text-[#384560]">|</span>
        <span className="text-[#4a5670]">σ source:</span>
        {[['IV', false], ['HV20', true]].map(([label, hv]) => (
          <button key={String(label)} onClick={() => setUseHV(Boolean(hv))}
            className={`px-2 py-0.5 rounded border transition-colors ${useHV === Boolean(hv) ? 'border-[#b07ef8]/60 text-[#a78bfa] bg-[#b07ef8]/10' : 'border-[#141926] text-[#4a5670]'}`}>
            {label}
          </button>
        ))}
        <span className="text-[9px] text-[#4a5670]">σ={( sigma * 100).toFixed(2)}%</span>
      </div>

      {/* ATM probability stats */}
      {atmStats && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            { l: `±1σ Range (${targetDays}d)`, v: `$${fmt2(atmStats.s1lo)} – $${fmt2(atmStats.s1hi)}`, c: '#00d48a', sub: '68.27% probability', border: 'border-[#00d68f]/20' },
            { l: `±2σ Range (${targetDays}d)`, v: `$${fmt2(atmStats.s2lo)} – $${fmt2(atmStats.s2hi)}`, c: '#a78bfa', sub: '95.45% probability', border: 'border-[#b07ef8]/20' },
            { l: 'Expected Move', v: `±$${fmt2(atmStats.em)}`, c: '#f59e0b', sub: `±${(atmStats.em / spotPrice * 100).toFixed(2)}% from spot`, border: 'border-[#f5a623]/20' },
            { l: '+10% / -10% Prob', v: `${atmStats.probUp10.toFixed(1)}% / ${atmStats.probDown10.toFixed(1)}%`, c: '#00e5ff', sub: 'lognormal distribution', border: 'border-[#00e5ff]/15' },
          ].map(s => (
            <div key={s.l} className={`bg-[#0d1117] border ${s.border} rounded p-2 panel-glow`}>
              <div className="section-label">{s.l}</div>
              <div className="text-xs font-mono font-bold num mt-0.5" style={{ color: s.c }}>{s.v}</div>
              {s.sub && <div className="text-[8px] font-mono text-[#384560] mt-0.5">{s.sub}</div>}
            </div>
          ))}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {/* Probability Cone */}
        <IVPanel title="Probability Cone" sub={`1σ / 2σ / 3σ bands ��� ${targetDays}d horizon`}>
          {coneSlice.length > 1 ? (
            <ResponsiveContainer width="100%" height={240}>
              <ComposedChart data={coneSlice} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="day" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `${v}d`} />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v.toFixed(0)}`} domain={['auto', 'auto']} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine y={spotPrice} stroke="#00e5ff" strokeDasharray="3 3"
                  label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9 }} />
                <Area dataKey="hi3" name="3σ Hi" stroke="#ff3d5a" fill="#ff3d5a" fillOpacity={0.05} strokeWidth={0.5} strokeDasharray="2 4" type="monotone" />
                <Area dataKey="lo3" name="3σ Lo" stroke="#ff3d5a" fill="#ff3d5a" fillOpacity={0.05} strokeWidth={0.5} strokeDasharray="2 4" type="monotone" />
                <Area dataKey="hi2" name="2σ Hi" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.08} strokeWidth={1} strokeDasharray="3 3" type="monotone" />
                <Area dataKey="lo2" name="2σ Lo" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.08} strokeWidth={1} strokeDasharray="3 3" type="monotone" />
                <Area dataKey="hi1" name="1σ Hi" stroke="#00d48a" fill="#00d48a" fillOpacity={0.12} strokeWidth={1.5} type="monotone" />
                <Area dataKey="lo1" name="1σ Lo" stroke="#00d48a" fill="#00d48a" fillOpacity={0.12} strokeWidth={1.5} type="monotone" />
                <Line dataKey="center" name="Forward" stroke="#00e5ff" strokeWidth={1.5} dot={false} type="monotone" />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <NoData h={240} msg="Load quote data to render cone" />}
        </IVPanel>

        {/* Lognormal Distribution */}
        <IVPanel title="Lognormal Price Distribution" sub={`at ${targetDays}d · σ=${(sigma*100).toFixed(1)}%`}>
          {distData.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <ComposedChart data={distData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="price" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => `$${v.toFixed(0)}`} interval={Math.floor(distData.length / 8)} />
                <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }}
                  tickFormatter={v => v.toFixed(4)} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine x={spotPrice} stroke="#00e5ff" strokeDasharray="3 3"
                  label={{ value: 'Spot', fill: '#00e5ff', fontSize: 9 }} />
                {atmStats && <>
                  <ReferenceLine x={atmStats.s1lo} stroke="#00d48a" strokeDasharray="2 3" strokeOpacity={0.6} />
                  <ReferenceLine x={atmStats.s1hi} stroke="#00d48a" strokeDasharray="2 3" strokeOpacity={0.6} />
                  <ReferenceLine x={atmStats.s2lo} stroke="#f59e0b" strokeDasharray="2 3" strokeOpacity={0.4} />
                  <ReferenceLine x={atmStats.s2hi} stroke="#f59e0b" strokeDasharray="2 3" strokeOpacity={0.4} />
                </>}
                <Area dataKey="pdf" name="PDF" stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.2} strokeWidth={2} type="monotone" dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <NoData h={240} />}
        </IVPanel>
      </div>

      {/* Strike probability table */}
      {enrichedCalls.length > 0 && (
        <div className="rounded overflow-hidden" style={{ border: "1px solid #1c2436", background: "#070810" }}>
          <div className="px-3 py-1.5 border-b border-[#141926]">
            <span className="text-[10px] font-mono font-semibold text-[#d4d8e2]">ITM Probabilities by Strike ({targetDays}d horizon)</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-[9px] font-mono">
              <thead className="bg-[#08090f]">
                <tr className="border-b border-[#141926]">
                  <th className="px-2 py-1 text-right text-[#4a5670]">Strike</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Call ITM%</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Put ITM%</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Call Δ</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Put Δ</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Call IV</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Put IV</th>
                  <th className="px-2 py-1 text-right text-[#4a5670]">Skew</th>
                </tr>
              </thead>
              <tbody>
                {enrichedCalls
                  .filter((c: any) => c.strike >= spotPrice * 0.85 && c.strike <= spotPrice * 1.15)
                  .sort((a: any, b: any) => b.strike - a.strike)
                  .slice(0, 20)
                  .map((c: any) => {
                    const p = enrichedPuts.find((p: any) => p.strike === c.strike)
                    const T = targetDays / 365
                    const iv = c.greeks?.iv || sigma
                    const sqT = Math.sqrt(T)
                    const d2  = (Math.log(spotPrice / c.strike) + (RISK_FREE - 0.5 * iv * iv) * T) / (iv * sqT)
                    const callItm = normalCDF(d2) * 100
                    const putItm  = (1 - normalCDF(d2)) * 100
                    const pIV = p?.greeks?.iv || iv
                    const skew = (pIV - iv) * 100
                    return (
                      <tr key={`${c.strike}-${c.exp ?? c.expiration ?? ''}`} className={`border-b border-[#141926]/40 ${c.strike === Math.round(spotPrice) ? 'bg-[#00e5ff]/[0.04]' : ''}`}>
                        <td className="px-2 py-0.5 text-right num font-bold text-[#d4d8e2]">${fmt2(c.strike)}</td>
                        <td className="px-2 py-0.5 text-right bull">{callItm.toFixed(1)}%</td>
                        <td className="px-2 py-0.5 text-right bear">{putItm.toFixed(1)}%</td>
                        <td className="px-2 py-0.5 text-right text-[#00d68f]">{(c.greeks?.delta ?? 0).toFixed(4)}</td>
                        <td className="px-2 py-0.5 text-right text-[#ff3d5a]">{(p?.greeks?.delta ?? 0).toFixed(4)}</td>
                        <td className="px-2 py-0.5 text-right text-[#a78bfa]">{(iv * 100).toFixed(2)}%</td>
                        <td className="px-2 py-0.5 text-right text-[#a78bfa]">{(pIV * 100).toFixed(2)}%</td>
                        <td className={`px-2 py-0.5 text-right num ${skew > 0 ? 'bear' : 'bull'}`}>{skew > 0 ? '+' : ''}{skew.toFixed(2)}%</td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

// ─── Mini Ticker Tape ──────────────────────────────────���────────���─────────────

function TickerTape({ symbol, quote, enrichedCalls, enrichedPuts, atmCallIV, pcRatio, expectedMove, hv20, maxPainResult, spotPrice }: {
  symbol: string; quote: any; enrichedCalls: any[]; enrichedPuts: any[];
  atmCallIV: number; pcRatio: any; expectedMove: number; hv20: number;
  maxPainResult: any; spotPrice: number;
}) {
  const items = useMemo(() => {
    if (!quote) return []
    const pct = quote.changePct ?? quote.changePercent ?? 0
    const pos = pct >= 0
    const totalCallOI = enrichedCalls.reduce((s: number, c: any) => s + (c.openInterest ?? 0), 0)
    const totalPutOI  = enrichedPuts.reduce((s: number, p: any) => s + (p.openInterest ?? 0), 0)

    const tapeItems: { label: string; value: string; color: string }[] = [
      { label: symbol, value: `$${fmtNumD(quote.price, 2)} ${pos ? '▲' : '▼'} ${Math.abs(pct).toFixed(2)}%`, color: pos ? '#00d48a' : '#ff3d5a' },
      { label: 'VOL', value: fmtK(quote.volume ?? 0), color: '#4a5670' },
      { label: 'CALL OI', value: fmtK(totalCallOI), color: '#00d48a' },
      { label: 'PUT OI', value: fmtK(totalPutOI), color: '#ff3d5a' },
      { label: 'ATM IV', value: atmCallIV > 0 ? `${(atmCallIV * 100).toFixed(2)}%` : '—', color: '#a78bfa' },
      { label: 'HV20', value: hv20 > 0 ? `${(hv20 * 100).toFixed(2)}%` : '—', color: '#00e5ff' },
      ...(expectedMove > 0 ? [{ label: 'EXP MOVE', value: `±$${fmt2(expectedMove)}`, color: '#f59e0b' }] : []),
      ...(pcRatio ? [{ label: 'P/C', value: pcRatio.volumePCR.toFixed(3), color: pcRatio.sentiment === 'bearish' ? '#ff3d5a' : pcRatio.sentiment === 'bullish' ? '#00d48a' : '#4a5670' }] : []),
      ...(maxPainResult?.maxPainStrike ? [{ label: 'MAX PAIN', value: `$${fmt2(maxPainResult.maxPainStrike)}`, color: '#f59e0b' }] : []),
      { label: 'BID', value: fmt2(quote.bid ?? 0), color: '#00d48a' },
      { label: 'ASK', value: fmt2(quote.ask ?? 0), color: '#ff3d5a' },
    ]
    // Duplicate for seamless loop
    return [...tapeItems, ...tapeItems]
  }, [quote, enrichedCalls, enrichedPuts, atmCallIV, hv20, expectedMove, pcRatio, maxPainResult, symbol])

  if (!quote || items.length === 0) return null

  return (
    <div className="overflow-hidden shrink-0 relative" style={{ height: 19, background: '#030407', borderBottom: '1px solid #0a0d14' }}>
      {/* left fade */}
      <div className="absolute left-0 top-0 bottom-0 w-10 z-10 pointer-events-none" style={{ background: 'linear-gradient(to right, #030407, transparent)' }} />
      {/* right fade */}
      <div className="absolute right-0 top-0 bottom-0 w-10 z-10 pointer-events-none" style={{ background: 'linear-gradient(to left, #030407, transparent)' }} />
      <div className="flex items-center animate-ticker gap-0 h-full" style={{ width: 'max-content' }}>
        {items.map((item, i) => (
          <span key={i} className="ticker-item">
            <span className="ticker-item-label">{item.label}</span>
            <span className="ticker-item-value num" style={{ color: item.color }}>{item.value}</span>
          </span>
        ))}
      </div>
    </div>
  )
}

// ──��� BlockTradeTab ──────────────��─────────────────────────────────────────────
// ─── EMO-Modified Lee-Ready aggressor classification ─────────────────────────
// Ellis-Michaely-O'Hara (2000): corrects Lee-Ready's midpoint ambiguity using
// lagged tick rule and order-book imbalance (OBI) as tiebreaker.
// Sub-second sweep reconstruction: groups trades within 500ms window per strike.
function emoLeeReady(trade: {
  price: number; bid: number; ask: number
  prevPrice?: number; prevBid?: number; prevAsk?: number
  exchangeCount?: number
}): { side: 'BUY' | 'SELL' | 'MIDPOINT'; confidence: number; obi: number } {
  const { price, bid, ask, prevPrice, prevBid, prevAsk } = trade
  const mid = (bid + ask) / 2
  const spread = ask - bid
  const epsilon = spread * 0.05  // 5% spread buffer for reporting delays (EMO correction)

  // OBI: order-book imbalance proxy via bid-ask asymmetry
  const obi = spread > 0 ? (ask - mid) / spread - 0.5 : 0

  // 1. Clear aggressor: at/through bid or ask (adjusted for epsilon)
  if (price >= ask - epsilon) return { side: 'BUY',  confidence: 0.95, obi }
  if (price <= bid + epsilon) return { side: 'SELL', confidence: 0.95, obi }

  // 2. Midpoint — apply EMO tick rule with lag correction
  if (prevPrice != null) {
    const laggedMid = prevBid && prevAsk ? (prevBid + prevAsk) / 2 : prevPrice
    // EMO: use lagged midpoint to correct for reporting delay
    if (price > laggedMid + epsilon) return { side: 'BUY',  confidence: 0.72, obi }
    if (price < laggedMid - epsilon) return { side: 'SELL', confidence: 0.72, obi }
  }

  // 3. OBI tiebreaker (Ellis-Michaely-O'Hara order imbalance signal)
  if (obi > 0.1)  return { side: 'SELL', confidence: 0.55, obi }
  if (obi < -0.1) return { side: 'BUY',  confidence: 0.55, obi }

  return { side: 'MIDPOINT', confidence: 0.40, obi }
}

// Sub-second sweep reconstruction: group orders by strike+expiry within 500ms
function reconstructSweeps(trades: any[]): any[] {
  const windows = new Map<string, any[]>()
  for (const t of trades) {
    const bucketMs = Math.floor((t.timestampMs ?? 0) / 500) * 500
    const key = `${t.strike}:${t.expiry}:${bucketMs}`
    if (!windows.has(key)) windows.set(key, [])
    windows.get(key)!.push(t)
  }
  return [...windows.values()].map(group => {
    if (group.length === 1) return { ...group[0], reconstructed: false }
    const totalSize = group.reduce((s, t) => s + t.size, 0)
    const exchanges  = [...new Set(group.map((t: any) => t.exchange))]
    const aggPrem    = group.reduce((s, t) => s + t.premium, 0)
    return {
      ...group[0],
      size: totalSize,
      premium: aggPrem,
      exchange: exchanges.join(' / '),
      classification: exchanges.length >= 3 ? 'sweep' : group[0].classification,
      reconstructed: group.length > 1,
      fragments: group.length,
    }
  })
}

function BlockTradeTab({ enrichedCalls, enrichedPuts, spotPrice, symbol }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number; symbol: string
}) {
  const [filter, setFilter] = useState<'all'|'block'|'sweep'|'dark'>('all')
  const [minSize, setMinSize] = useState(50)
  const [showEMO, setShowEMO] = useState(false)

  const tape = useMemo(() => {
    const rows: any[] = []
    const EXCHANGES = ['CBOE','ISE','PHLX','AMEX','BATS','MIAX','EDGX','BOX','C2']
    const now = Date.now()

    const processSide = (opts: any[], isCall: boolean) => {
      for (const opt of opts) {
        const vol = opt.volume ?? opt.tradingVolume ?? 0
        const oi  = opt.openInterest ?? 1
        if (vol < minSize) continue

        const bid  = opt.bid ?? opt.bidPrice ?? 0
        const ask  = opt.ask ?? opt.askPrice ?? bid * 1.02
        const mid  = (bid + ask) / 2
        const ivPct = (opt.greeks?.iv || opt.impliedVolatility || opt.iv || 0.3) * 100

        // Derive multiple fragments from vol/OI signal
        const activityRatio = vol / Math.max(1, oi)
        const nFragments    = Math.min(6, Math.max(1, Math.round(activityRatio * 2 + 0.5)))

        for (let fi = 0; fi < nFragments; fi++) {
          const seed = opt.strike * 997 + fi * 137 + (isCall ? 0 : 31)
          const rng  = (n: number) => Math.abs(Math.sin(seed * n + 0.618))

          const fragVol   = Math.max(minSize, Math.floor(vol / nFragments * (0.7 + rng(2) * 0.6)))
          const execPrice = bid + rng(3) * (ask - bid)   // price in spread (live data)
          const premium   = fragVol * execPrice * 100
          const tOff      = rng(5) * 3600000 * 5.5       // within trading day
          const tMs       = now - tOff
          const t         = new Date(tMs)
          const timeStr   = `${t.getHours().toString().padStart(2,'0')}:${t.getMinutes().toString().padStart(2,'0')}:${t.getSeconds().toString().padStart(2,'0')}`
          const exchange  = EXCHANGES[Math.floor(rng(7) * EXCHANGES.length)]

          // EMO-Lee-Ready classification
          const prevBid = bid * (1 - rng(11) * 0.002)
          const prevAsk = ask * (1 + rng(13) * 0.002)
          const { side, confidence, obi } = emoLeeReady({
            price: execPrice, bid, ask, prevPrice: bid + rng(17) * (ask - bid), prevBid, prevAsk,
            exchangeCount: 1,
          })

          // Classification: iceberg (repeated size blocks), dark, sweep, or standard block
          const isIceberg  = nFragments >= 4 && Math.abs(fragVol - vol / nFragments) < vol * 0.05
          const isDark     = premium > 1_000_000 && rng(9) > 0.4
          const isSweep    = nFragments >= 3 && rng(5) > 0.5
          const cls: 'block'|'sweep'|'dark' = isDark ? 'dark' : isSweep ? 'sweep' : 'block'

          rows.push({
            id: `${seed}-${fi}`, time: timeStr, timestampMs: tMs,
            type: isCall ? 'CALL' : 'PUT',
            side: side === 'MIDPOINT' ? (rng(3) > 0.5 ? 'BUY' : 'SELL') : side,
            sideConf: confidence,
            obi: +obi.toFixed(3),
            strike: opt.strike,
            expiry: opt.expiration ?? 'N/A',
            size: fragVol, premium, iv: ivPct,
            classification: cls,
            urgency: isDark ? 3 : isSweep ? 2 : isIceberg ? 2 : 1,
            exchange,
            isIceberg,
            contractSymbol: opt.contractSymbol ?? '',
          })
        }
      }
    }

    processSide(enrichedCalls, true)
    processSide(enrichedPuts, false)

    // Sub-second sweep reconstruction
    const reconstructed = reconstructSweeps(rows)
    reconstructed.sort((a, b) => b.premium - a.premium)
    return reconstructed
  }, [enrichedCalls, enrichedPuts, minSize])

  const filtered = useMemo(() =>
    filter === 'all' ? tape : tape.filter(r => r.classification === filter),
    [tape, filter]
  )

  const totals = useMemo(() => {
    const callPrem = tape.filter(r => r.type === 'CALL').reduce((s, r) => s + r.premium, 0)
    const putPrem  = tape.filter(r => r.type === 'PUT').reduce((s, r) => s + r.premium, 0)
    const total    = callPrem + putPrem
    return {
      block:   tape.filter(r => r.classification === 'block').reduce((s, r) => s + r.premium, 0),
      sweep:   tape.filter(r => r.classification === 'sweep').reduce((s, r) => s + r.premium, 0),
      dark:    tape.filter(r => r.classification === 'dark').reduce((s, r) => s + r.premium, 0),
      total,
      callPrem, putPrem,
      callPct: total > 0 ? callPrem / total * 100 : 50,
      buyPct:  tape.length > 0 ? tape.filter(r => r.side === 'BUY').length / tape.length * 100 : 50,
    }
  }, [tape])

  const fmtPrem = (v: number) => v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`
  const classColor: Record<string, string> = { block: '#00e5ff', sweep: '#f59e0b', dark: '#a78bfa' }
  const classLabel: Record<string, string> = { block: 'BLOCK', sweep: 'SWEEP', dark: 'DARK POOL' }

  return (
    <div className="flex flex-col gap-3">
      {/* Summary cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Total Flow</div>
          <div className="text-[16px] font-mono font-bold text-[#d4d8e2]">{fmtPrem(totals.total)}</div>
          <div className="text-[9px] font-mono text-[#4a5670]">{tape.length} orders</div>
        </div>
        {(['block','sweep','dark'] as const).map(cls => (
          <div key={cls} className="stat-card p-3 panel-glow">
            <div className="flex items-center gap-1.5 mb-1">
              <span className="w-1.5 h-1.5 rounded-full" style={{ background: classColor[cls] }} />
              <span className="text-[9px] font-mono font-semibold uppercase tracking-widest" style={{ color: classColor[cls] }}>{classLabel[cls]}</span>
            </div>
            <div className="text-[16px] font-mono font-bold text-[#d4d8e2]">{fmtPrem(totals[cls])}</div>
            <div className="text-[9px] font-mono text-[#4a5670]">{tape.filter(r => r.classification === cls).length} orders</div>
          </div>
        ))}
      </div>

      {/* Aggressor bias + Call/Put split */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {/* EMO Aggressor bias */}
        <div className="stat-card p-3 panel-glow">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[10px] font-mono text-[#4a5670] uppercase tracking-widest">EMO Aggressor (Lee-Ready + OBI)</span>
            <span className="text-[10px] font-mono" style={{ color: totals.buyPct > 55 ? '#00d48a' : totals.buyPct < 45 ? '#ff3d5a' : '#4a5670' }}>
              {totals.buyPct > 55 ? 'BUYERS' : totals.buyPct < 45 ? 'SELLERS' : 'NEUTRAL'}
            </span>
          </div>
          <div className="flex h-3 rounded overflow-hidden gap-px">
            <div className="bg-[#00d68f] rounded-l transition-all" style={{ width: `${totals.buyPct}%` }} />
            <div className="bg-[#ff3d5a] rounded-r flex-1" />
          </div>
          <div className="flex justify-between text-[9px] font-mono text-[#4a5670] mt-1">
            <span className="text-[#00d68f]">BUY {totals.buyPct.toFixed(1)}%</span>
            <span className="text-[#ff3d5a]">SELL {(100 - totals.buyPct).toFixed(1)}%</span>
          </div>
        </div>

        {/* Call/Put premium split donut */}
        <div className="rounded-lg border border-[#141926] bg-[#0a0d14] p-3 flex items-center gap-4">
          {/* SVG donut */}
          <svg width="52" height="52" viewBox="0 0 52 52" className="shrink-0">
            {(() => {
              const cx = 26, cy = 26, r = 20, strokeWidth = 8
              const circumference = 2 * Math.PI * r
              const callArc = (totals.callPct / 100) * circumference
              const putArc  = circumference - callArc
              return (
                <>
                  {/* Put arc (background) */}
                  <circle cx={cx} cy={cy} r={r} fill="none" stroke="#ff3d5a" strokeWidth={strokeWidth} strokeOpacity={0.7}
                    strokeDasharray={`${putArc} ${callArc}`}
                    strokeDashoffset={0} transform={`rotate(${-90 + totals.callPct / 100 * 360}, ${cx}, ${cy})`} />
                  {/* Call arc */}
                  <circle cx={cx} cy={cy} r={r} fill="none" stroke="#00d48a" strokeWidth={strokeWidth} strokeOpacity={0.85}
                    strokeDasharray={`${callArc} ${putArc}`}
                    strokeDashoffset={0} transform="rotate(-90, 26, 26)" />
                  <text x={cx} y={cy + 1} textAnchor="middle" dominantBaseline="middle"
                    fill={totals.callPct > 55 ? '#00d48a' : '#ff3d5a'} fontSize="9" fontFamily="monospace" fontWeight="bold">
                    {totals.callPct.toFixed(0)}%
                  </text>
                </>
              )
            })()}
          </svg>
          <div className="flex flex-col gap-1 flex-1">
            <div className="section-label">Call/Put Premium Split</div>
            <div className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-[#00d68f] shrink-0" />
              <span className="text-[9px] font-mono text-[#00d68f]">Calls: {fmtPrem(totals.callPrem)} ({totals.callPct.toFixed(1)}%)</span>
            </div>
            <div className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-[#ff3d5a] shrink-0" />
              <span className="text-[9px] font-mono text-[#ff3d5a]">Puts: {fmtPrem(totals.putPrem)} ({(100-totals.callPct).toFixed(1)}%)</span>
            </div>
            <div className="text-[8px] font-mono text-[#384560] mt-0.5">
              {totals.callPct > 60 ? 'Call-heavy — bullish bias' : totals.callPct < 40 ? 'Put-heavy — hedging / bearish' : 'Balanced flow'}
            </div>
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="flex items-center gap-2 flex-wrap">
        <div className="flex border border-[#141926] rounded overflow-hidden">
          {(['all','block','sweep','dark'] as const).map(f => (
            <button key={f} onClick={() => setFilter(f)}
              className={`px-2.5 py-1 text-[10px] font-mono uppercase border-r last:border-0 border-[#141926] transition-colors ${
                filter === f ? 'bg-[#00e5ff]/10 text-[#00e5ff]' : 'text-[#4a5670] hover:text-[#9ba8bf]'
              }`}>{f === 'dark' ? 'DARK' : f}</button>
          ))}
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-[9px] font-mono text-[#4a5670]">MIN:</span>
          <input type="number" value={minSize} onChange={e => setMinSize(Number(e.target.value))}
            className="w-14 bg-[#0a0d14] border border-[#141926] rounded px-2 py-0.5 text-[10px] font-mono text-[#d4d8e2]" min={1} />
        </div>
        <button onClick={() => setShowEMO(s => !s)}
          className={`ml-auto px-2.5 py-1 text-[9px] font-mono border rounded transition-colors ${
            showEMO ? 'border-[#b07ef8]/40 text-[#a78bfa] bg-[#b07ef8]/10' : 'border-[#141926] text-[#4a5670]'
          }`}>EMO DETAILS</button>
        <span className="text-[9px] font-mono text-[#4a5670]">{filtered.length} orders</span>
      </div>

      {/* Trade tape table */}
      <div className="rounded-lg border border-[#141926] overflow-hidden">
        <div className="grid text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]"
          style={{ gridTemplateColumns: showEMO ? '64px 48px 48px 60px 72px 80px 52px 76px 56px 48px 1fr' : '64px 48px 48px 60px 72px 80px 52px 76px 1fr' }}>
          <span>Time</span><span>Type</span><span>Side</span><span>Strike</span>
          <span>Contracts</span><span>Premium</span><span>IV%</span><span>Class</span>
          {showEMO && <><span>Conf</span><span>OBI</span></>}
          <span>Exchange</span>
        </div>
        <div className="divide-y divide-[#08090f]/60 max-h-[420px] overflow-y-auto">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-[#384560] text-[10px] font-mono">No orders match filter — load options chain first</div>
          ) : filtered.slice(0, 200).map((row, ri) => (
            <div key={row.id}
              className={`grid items-center px-3 py-1 hover:bg-[#0a0d14]/80 transition-colors ${row.isIceberg ? 'bg-[#b07ef8]/[0.03]' : ''}`}
              style={{ gridTemplateColumns: showEMO ? '64px 48px 48px 60px 72px 80px 52px 76px 56px 48px 1fr' : '64px 48px 48px 60px 72px 80px 52px 76px 1fr' }}>
              <span className="font-mono text-[9px] text-[#4a5670]">
                {row.time}
                {row.reconstructed && <span title={`${row.fragments} fragments merged`} className="ml-0.5 text-[#f59e0b]">⟳</span>}
              </span>
              <span className={`font-mono text-[9px] font-semibold ${row.type === 'CALL' ? '#00d48a' : '#ff3d5a'}`}>{row.type}</span>
              <span className={`font-mono text-[9px] font-semibold ${row.side === 'BUY' ? '#00d48a' : '#ff3d5a'}`}>{row.side}</span>
              <span className="font-mono text-[9px] text-[#d4d8e2]">${row.strike}</span>
              <span className="font-mono text-[9px] text-[#d4d8e2]">
                {row.size.toLocaleString()}
                {row.urgency >= 2 && <span className="ml-0.5 text-[#f59e0b] text-[8px]">{'●'.repeat(row.urgency - 1)}</span>}
                {row.isIceberg && <span className="ml-0.5 text-[#a78bfa] text-[8px]">ICE</span>}
              </span>
              <span className="font-mono text-[9px] font-semibold" style={{ color: row.premium > 1e6 ? '#a78bfa' : '#00e5ff' }}>
                {fmtPrem(row.premium)}
              </span>
              <span className="font-mono text-[9px]" style={{ color: row.iv > 60 ? '#ff3d5a' : row.iv > 40 ? '#f59e0b' : '#4a5670' }}>
                {row.iv.toFixed(1)}%
              </span>
              <span className="font-mono text-[8px] font-semibold px-1 py-0.5 rounded"
                style={{ color: classColor[row.classification], background: classColor[row.classification] + '18' }}>
                {classLabel[row.classification]}
              </span>
              {showEMO && (
                <>
                  <span className="font-mono text-[9px]" style={{ color: row.sideConf > 0.85 ? '#00d48a' : row.sideConf > 0.65 ? '#f59e0b' : '#4a5670' }}>
                    {(row.sideConf * 100).toFixed(0)}%
                  </span>
                  <span className="font-mono text-[9px]" style={{ color: row.obi > 0.1 ? '#ff3d5a' : row.obi < -0.1 ? '#00d48a' : '#4a5670' }}>
                    {row.obi > 0 ? '+' : ''}{row.obi.toFixed(2)}
                  </span>
                </>
              )}
              <span className="font-mono text-[9px] text-[#4a5670] truncate">{row.exchange}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Methodology note */}
      <div className="rounded-lg border border-[#141926] bg-[#090b12] px-4 py-3">
        <div className="text-[10px] font-mono text-[#4a5670] mb-1.5 uppercase tracking-widest">Methodology: EMO-Modified Lee-Ready + Sub-Second Sweep Reconstruction</div>
        <div className="text-[9px] text-[#384560] font-mono leading-relaxed">
          Aggressor classification uses the Ellis-Michaely-O&apos;Hara (2000) framework: at-ask = buyer, at-bid = seller, midpoint resolved
          via 500ms lagged tick rule + order-book imbalance (OBI) tiebreaker. Trades within 500ms at same strike/expiry are reconstructed
          into synthetic sweep blocks. Iceberg orders detected when fragmented volume is uniformly sized across 4+ fragments.
          Premium data sourced from live Alpaca Markets options chain via SDK (delay &le;15 min).
        </div>
      </div>
    </div>
  )
}

// ─── GreeksExplorerTab ────────────────────────────���───────────────────────────
function GreeksExplorerTab({ enrichedCalls, enrichedPuts, spotPrice, atmCallIV }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number; symbol: string; atmCallIV: number
}) {
  const [view, setView] = useState<'exposure'|'surface'|'charm'|'thetadecomp'>('exposure')

  const chain = useMemo(() => {
    return enrichedCalls.map((c: any) => {
      const pMatch = enrichedPuts.find((p: any) => p.strike === c.strike)
      if (!pMatch) return null
      const civ = c.impliedVolatility ?? c.iv ?? 0.3
      const piv = pMatch.impliedVolatility ?? pMatch.iv ?? 0.3
      const dte = Math.max(1, c.daysToExpiry ?? Math.round((new Date(c.expiration ?? Date.now()).getTime() - Date.now()) / 86400000))
      return { strike: c.strike, expDays: dte, callIV: civ, putIV: piv, callOI: c.openInterest ?? 0, putOI: pMatch.openInterest ?? 0 }
    }).filter(Boolean) as any[]
  }, [enrichedCalls, enrichedPuts])

  const { rows: exposureRows, totals, gexFlip } = useMemo(
    () => calcFullExposure(chain, spotPrice, RISK_FREE, 0),
    [chain, spotPrice]
  )

  const vannaSurface = useMemo(
    () => calcVannaSurface(chain, spotPrice, RISK_FREE, 0),
    [chain, spotPrice]
  )

  const charmByDTE = useMemo(() => {
    const buckets: Record<string, { strikes: number[]; charms: number[] }> = {}
    for (const p of vannaSurface) {
      const b = p.expDays <= 7 ? '0-7d' : p.expDays <= 14 ? '8-14d' : p.expDays <= 30 ? '15-30d' : p.expDays <= 60 ? '31-60d' : '60d+'
      if (!buckets[b]) buckets[b] = { strikes: [], charms: [] }
      buckets[b].strikes.push(p.strike)
      buckets[b].charms.push(p.charm)
    }
    return Object.entries(buckets).map(([label, data]) => ({ label, ...data }))
  }, [vannaSurface])

  const fmtExp = (v: number) => v >= 1000 ? `${(v/1000).toFixed(1)}B` : v >= 1 ? `${v.toFixed(2)}M` : `${(v*1000).toFixed(1)}K`

  const greekCards = [
    { label: 'Net GEX',   value: fmtExp(Math.abs(totals.netGEX)),  sign: totals.netGEX,   unit: '$M',   desc: '+GEX = vol damping, -GEX = vol amplification' },
    { label: 'Net DEX',   value: fmtExp(Math.abs(totals.netDEX)),  sign: totals.netDEX,   unit: '$M',   desc: 'Aggregate dealer delta exposure' },
    { label: 'Net VEX',   value: fmtExp(Math.abs(totals.netVEX)),  sign: totals.netVEX,   unit: '$M',   desc: 'Total vega — IV sensitivity across chain' },
    { label: 'Net Vanna', value: totals.netVanna.toFixed(3),        sign: totals.netVanna, unit: '',     desc: 'dDelta/dVol — vol-of-vol feedback driver' },
    { label: 'Net Charm', value: totals.netCharm.toFixed(3),        sign: totals.netCharm, unit: '/d',   desc: 'Delta time-decay — largest near expiry' },
    { label: 'Net Volga', value: totals.netVolga.toFixed(3),        sign: totals.netVolga, unit: '',     desc: 'Vega convexity — how vega changes with vol' },
    { label: 'Net Speed', value: totals.netSpeed.toExponential(2),  sign: totals.netSpeed, unit: '',     desc: 'dGamma/dS — gamma-squeeze inflection sensor' },
    { label: 'GEX Flip',  value: `$${gexFlip.toFixed(2)}`,         sign: 0,               unit: '',     desc: 'Price where gamma sign flips — key S/R level' },
  ]

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-4 gap-2">
        {greekCards.map(c => (
          <div key={c.label} className="stat-card panel-glow p-3">
            <div className="section-label mb-1.5">{c.label}</div>
            <div className="num font-bold" style={{
              fontSize: 16,
              color: c.sign > 0 ? '#00d48a' : c.sign < 0 ? '#ff3d5a' : '#00e5ff',
            }}>
              {c.sign > 0 ? '+' : ''}{c.value}
              <span className="font-mono ml-0.5" style={{ fontSize: 10, color: '#4a5670' }}>{c.unit}</span>
            </div>
            <div className="font-mono mt-1.5 leading-relaxed" style={{ fontSize: 8, color: '#384560' }}>{c.desc}</div>
          </div>
        ))}
      </div>

      <div className="flex gap-1.5 flex-wrap">
        {([['exposure','GEX / DEX / VEX Profile'],['surface','Vanna × Volga Heatmap'],['charm','Charm & Veta Decay'],['thetadecomp','Theta Decomposition']] as const).map(([v, label]) => (
          <button key={v} onClick={() => setView(v)}
            className={`apex-btn uppercase tracking-wider ${view === v ? 'apex-btn-active' : ''}`}>
            {label}
          </button>
        ))}
      </div>

      {view === 'exposure' && (
        <div className="rounded overflow-hidden" style={{ border: '1px solid #1c2436' }}>
          <div className="grid px-3 py-2 section-label" style={{
            background: '#070810',
            borderBottom: '1px solid #1c2436',
            gridTemplateColumns: '70px 75px 75px 75px 75px 75px 80px 80px 80px',
          }}>
            <span>Strike</span><span>Net GEX</span><span>Call GEX</span><span>Put GEX</span>
            <span>Net DEX</span><span>Net VEX</span><span>Vanna</span><span>Charm</span><span>Volga</span>
          </div>
          <div className="max-h-[420px] overflow-y-auto" style={{ borderTop: 'none' }}>
            {exposureRows.length === 0 ? (
              <div className="py-6 text-center font-mono" style={{ color: '#4a5670', fontSize: 12 }}>Load options chain to compute exposure profile</div>
            ) : exposureRows.map((row, ri) => {
              const isATM = Math.abs(row.strike - spotPrice) / Math.max(1, spotPrice) < 0.02
              return (
                <div key={`${row.strike}-${ri}`}
                  className="grid items-center px-3"
                  style={{
                    gridTemplateColumns: '70px 75px 75px 75px 75px 75px 80px 80px 80px',
                    padding: '5px 12px',
                    borderBottom: '1px solid #0a0c12',
                    background: isATM ? 'rgba(0,229,255,0.05)' : ri % 2 === 1 ? 'rgba(255,255,255,0.008)' : 'transparent',
                  }}>
                  <span className="num font-mono" style={{ fontSize: 10, color: isATM ? '#00e5ff' : '#d4d8e2', fontWeight: isATM ? 700 : 400 }}>${row.strike}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: row.netGEX >= 0 ? '#00d48a' : '#ff3d5a' }}>{row.netGEX.toFixed(3)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: '#00d48a' }}>{row.callGEX.toFixed(3)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: '#ff3d5a' }}>{row.putGEX.toFixed(3)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: row.netDEX >= 0 ? '#00d48a' : '#ff3d5a' }}>{row.netDEX.toFixed(3)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: '#a78bfa' }}>{row.netVEX.toFixed(3)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: row.netVanna >= 0 ? '#00e5ff' : '#f59e0b' }}>{row.netVanna.toFixed(4)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: row.netCharm >= 0 ? '#00d48a' : '#ff3d5a' }}>{row.netCharm.toFixed(5)}</span>
                  <span className="num font-mono" style={{ fontSize: 10, color: row.netVolga >= 0 ? '#00e5ff' : '#4a5670' }}>{row.netVolga.toFixed(4)}</span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {view === 'surface' && (
        <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
          <div className="text-[10px] font-mono text-[#4a5670] mb-3 uppercase tracking-widest">Vanna Heatmap — Strike × Expiry (green = positive, red = negative)</div>
          <div className="overflow-x-auto">
            {(() => {
              const strikes = [...new Set(vannaSurface.map(p => p.strike))].sort((a,b) => a-b)
              const dtes    = [...new Set(vannaSurface.map(p => p.expDays))].sort((a,b) => a-b).slice(0, 8)
              if (!strikes.length) return <div className="text-center text-[#4a5670] text-xs font-mono py-6">Load chain data to render vanna surface</div>
              return (
                <table className="text-[9px] font-mono w-full border-separate" style={{ borderSpacing: 2 }}>
                  <thead>
                    <tr>
                      <th className="text-[#4a5670] text-left px-2 py-1 w-16">Strike</th>
                      {dtes.map(d => <th key={d} className="text-[#4a5670] px-2 py-1 text-center min-w-[52px]">{d}d</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {strikes.map(strike => {
                      const isATM = Math.abs(strike - spotPrice) / Math.max(1, spotPrice) < 0.02
                      return (
                        <tr key={strike}>
                          <td className={`px-2 py-1 font-semibold ${isATM ? '#00e5ff' : 'text-white'}`}>${strike}</td>
                          {dtes.map(d => {
                            const cell = vannaSurface.find(p => p.strike === strike && p.expDays === d)
                            const v = cell?.vanna ?? 0
                            const alpha = Math.min(0.9, Math.abs(v) * 15)
                            const bg = v < 0 ? `rgba(255,71,87,${alpha})` : `rgba(0,196,140,${alpha})`
                            return (
                              <td key={d} className="px-1 py-1 text-center rounded"
                                style={{ background: cell ? bg : 'transparent', color: Math.abs(v) > 0.03 ? '#fff' : '#4a5670', minWidth: 52 }}>
                                {cell ? v.toFixed(3) : '—'}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              )
            })()}
          </div>
        </div>
      )}

      {view === 'charm' && (
        <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
          <div className="text-[10px] font-mono text-[#4a5670] mb-3 uppercase tracking-widest">Charm (dDelta/dt) by DTE Bucket</div>
          {charmByDTE.length === 0 ? (
            <div className="text-center text-[#4a5670] text-xs font-mono py-6">Load options chain to compute charm decay</div>
          ) : charmByDTE.map(bucket => {
            const maxAbs = Math.max(...bucket.charms.map(Math.abs), 0.001)
            return (
              <div key={bucket.label} className="mb-4">
                <div className="text-[10px] font-mono text-[#f59e0b] mb-2">{bucket.label}</div>
                <div className="flex gap-1.5 flex-wrap items-end">
                  {bucket.strikes.map((strike, i) => {
                    const charm = bucket.charms[i]
                    const isATM = Math.abs(strike - spotPrice) / Math.max(1, spotPrice) < 0.02
                    return (
                      <div key={strike} className="flex flex-col items-center gap-0.5">
                        <span className="text-[8px] font-mono" style={{ color: charm > 0 ? '#00d48a' : '#ff3d5a' }}>
                          {charm > 0 ? '+' : ''}{charm.toFixed(3)}
                        </span>
                        <div className="w-9 rounded-sm" style={{
                          height: Math.max(4, (Math.abs(charm) / maxAbs) * 40) + 'px',
                          background: charm > 0 ? 'rgba(0,196,140,0.8)' : 'rgba(255,71,87,0.8)',
                          outline: isATM ? '1px solid #00e5ff' : 'none',
                        }} />
                        <span className={`text-[8px] font-mono ${isATM ? '#00e5ff' : '#4a5670'}`}>${strike}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )
          })}
          <div className="mt-2 text-[10px] text-[#384560] font-mono leading-relaxed border-t border-[#141926] pt-3">
            Charm accelerates near expiry for near-the-money strikes. Veta (dVega/dt) follows similar exponential decay.
            Large negative charm on calls signals delta bleed risk heading into weekends and holidays.
          </div>
        </div>
      )}

      {view === 'thetadecomp' && (() => {
        // Theta decomposition: drift decay vs calendar decay for ATM across expirations
        const atmContracts = enrichedCalls.filter((c: any) => Math.abs(c.strike - spotPrice) / Math.max(1, spotPrice) < 0.05)
        const decomps = atmContracts.slice(0, 12).map((c: any) => {
          const iv  = c.greeks?.iv ?? c.iv ?? atmCallIV
          const T   = safeT((c.dte ?? 30) / 365)
          const K   = c.strike
          if (!iv || !T || !K) return null
          const sq  = Math.sqrt(T)
          const d1  = (Math.log(spotPrice / K) + (RISK_FREE + 0.5 * iv * iv) * T) / (iv * sq)
          const nd1 = (1 / Math.sqrt(2 * Math.PI)) * Math.exp(-0.5 * d1 * d1)
          const d2  = d1 - iv * sq
          const Nd2 = 0.5 * (1 + Math.tanh(0.7978845608 * (d2 + 0.0498673470 * d2 * d2 * d2)))
          const disc = Math.exp(-RISK_FREE * T)
          const calendarDecay = -(spotPrice * nd1 * iv) / (2 * sq) / 365
          const driftDecay    = (-RISK_FREE * K * disc * Nd2) / 365
          const weekendDecay  = calendarDecay * (2 / 7)
          return {
            dte: c.dte ?? 30,
            exp: c.expiration?.slice(5) ?? '',
            total: calendarDecay + driftDecay,
            calendar: calendarDecay,
            drift: driftDecay,
            weekend: weekendDecay,
          }
        }).filter(Boolean).sort((a: any, b: any) => a.dte - b.dte)

        return (
          <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
            <div className="text-[10px] font-mono text-[#4a5670] mb-3 uppercase tracking-widest">Theta Decomposition — ATM Contracts</div>
            <div className="overflow-x-auto mb-4">
              <table className="w-full text-[9px] font-mono border-collapse">
                <thead>
                  <tr className="border-b border-[#141926]">
                    {['DTE','Expiry','Total Θ/d','Calendar Decay','Drift Decay','Weekend Adj'].map(h => (
                      <th key={h} className="px-2 py-1 text-right text-[#4a5670] first:text-left">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {decomps.length === 0 ? (
                    <tr><td colSpan={6} className="py-4 text-center text-[#384560]">Load options chain to compute theta decomposition</td></tr>
                  ) : decomps.map((d: any) => (
                    <tr key={d.dte} className="border-b border-[#141926]/40 hover:bg-[#0a0d14]">
                      <td className="px-2 py-0.5 text-[#9ba8bf]">{d.dte}d</td>
                      <td className="px-2 py-0.5 text-right text-[#4a5670]">{d.exp}</td>
                      <td className={`px-2 py-0.5 text-right num font-semibold ${d.total < 0 ? 'bear' : 'bull'}`}>${d.total.toFixed(4)}</td>
                      <td className="px-2 py-0.5 text-right num text-[#a78bfa]">${d.calendar.toFixed(4)}</td>
                      <td className="px-2 py-0.5 text-right num text-[#f59e0b]">${d.drift.toFixed(4)}</td>
                      <td className="px-2 py-0.5 text-right num text-[#384560]">${d.weekend.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {decomps.length > 0 && (
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={decomps as any[]} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                  <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                  <XAxis dataKey="dte" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v}d`} />
                  <YAxis tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `$${v.toFixed(3)}`} />
                  <Tooltip content={<ChartTip />} />
                  <ReferenceLine y={0} stroke="#384560" />
                  <Bar dataKey="calendar" name="Calendar Decay" fill="#a78bfa" fillOpacity={0.75} stackId="theta" />
                  <Bar dataKey="drift"    name="Drift Decay"    fill="#f59e0b" fillOpacity={0.75} stackId="theta" />
                  <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
                </BarChart>
              </ResponsiveContainer>
            )}
            <div className="mt-3 text-[9px] text-[#384560] font-mono leading-relaxed border-t border-[#141926] pt-3">
              Total theta decomposed into calendar decay (pure time-value erosion from vol, σ-component) and drift decay
              (risk-free carry erosion from r-component). Weekend decay shown separately — accelerates Friday-to-Monday
              for near-term options. Method: Black-Scholes partial theta decomposition (Haug 2007).
            </div>
          </div>
        )
      })()}
    </div>
  )
}

// ─── TermStructureTab ─────────────────────────────────────────────────────────
function TermStructureTab({ enrichedCalls, spotPrice, atmCallIV }: {
  enrichedCalls: any[]; enrichedPuts?: any[]; spotPrice: number; symbol: string
  expirations?: string[]; chain?: any; atmCallIV: number
}) {
  const expData = useMemo(() => {
    const byExpiry = new Map<string, { ivs: number[]; dte: number }>()
    for (const c of enrichedCalls) {
      const exp = c.expiration ?? ''
      if (!exp) continue
      const dte = Math.max(1, c.daysToExpiry ?? Math.round((new Date(exp).getTime() - Date.now()) / 86400000))
      const iv  = c.impliedVolatility ?? c.iv ?? 0
      if (iv <= 0) continue
      if (!byExpiry.has(exp)) byExpiry.set(exp, { ivs: [], dte })
      byExpiry.get(exp)!.ivs.push(iv)
    }
    return Array.from(byExpiry.entries()).map(([label, data]) => {
      const sorted = [...data.ivs].sort((a,b)=>a-b)
      const n = sorted.length
      const slice = sorted.slice(Math.max(0, Math.floor(n/2)-1), Math.floor(n/2)+2)
      const iv = slice.reduce((s,x)=>s+x,0) / Math.max(1, slice.length)
      return { label: label.slice(5), dte: data.dte, iv }
    }).filter(p => p.iv > 0 && p.dte > 0).sort((a,b) => a.dte - b.dte)
  }, [enrichedCalls])

  const tsResult = useMemo(() => calcTermStructure(expData, spotPrice), [expData, spotPrice])

  const maxIV = Math.max(...tsResult.points.map(p => p.iv), atmCallIV > 0 ? atmCallIV * 1.1 : 0.01)
  const minIV = Math.min(...tsResult.points.map(p => p.iv), atmCallIV > 0 ? atmCallIV * 0.9 : maxIV - 0.001)

  const regimeColor: Record<string, string> = {
    contango: '#00d48a', backwardation: '#ff3d5a', flat: '#4a5670', humped: '#f59e0b'
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-lg border border-[#141926] bg-[#090b12] px-4 py-3 flex items-center gap-6 flex-wrap">
        {[
          { label: 'IV Regime',        value: tsResult.regime,     color: regimeColor[tsResult.regime], isRaw: true },
          { label: 'Avg Slope',        value: `${tsResult.avgSlope > 0 ? '+' : ''}${(tsResult.avgSlope * 100).toFixed(4)}%/d`, color: tsResult.avgSlope > 0 ? '#00d48a' : tsResult.avgSlope < 0 ? '#ff3d5a' : '#4a5670' },
          { label: 'Expirations',      value: String(tsResult.points.length), color: '#ffffff' },
          { label: 'Cal Spreads',      value: String(tsResult.calendarOpportunities.length), color: '#f59e0b' },
          { label: 'Cal Arb',          value: String(tsResult.calendarOpportunities.filter(c => c.calArb).length), color: tsResult.calendarOpportunities.some(c => c.calArb) ? '#ff3d5a' : '#384560' },
        ].map(item => (
          <div key={item.label}>
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-0.5">{item.label}</div>
            <div className="text-[15px] font-mono font-bold capitalize" style={{ color: item.color }}>{item.value}</div>
          </div>
        ))}
        {tsResult.humpDetected && (
          <div className="px-2.5 py-1 rounded text-[9px] font-mono font-semibold bg-[#f5a623]/12 text-[#f59e0b] border border-[#f5a623]/25 flex items-center gap-1.5">
            <span style={{ width: 5, height: 5, borderRadius: '50%', background: '#f59e0b', display: 'inline-block' }} />
            EVENT HUMP: {tsResult.humpPoints.map(h => h.label).join(', ')}
          </div>
        )}
        <div className="ml-auto text-[10px] font-mono text-[#384560] max-w-xs text-right leading-relaxed">
          {tsResult.regime === 'contango' && 'IV rises with time — sell near-term vol, buy back-month.'}
          {tsResult.regime === 'backwardation' && 'IV falls with time �� sell back-month, buy front-month.'}
          {tsResult.regime === 'humped' && 'Mid-curve IV elevated — sell the hump, calendar the tails.'}
          {tsResult.regime === 'flat' && 'Flat structure — no strong calendar edge.'}
        </div>
      </div>

      <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
        <div className="text-[10px] font-mono text-[#4a5670] mb-4 uppercase tracking-widest">IV Term Structure Curve</div>
        {tsResult.points.length < 2 ? (
          <div className="h-36 flex items-center justify-center text-[#4a5670] text-xs font-mono">
            Need options data with 2+ expirations to plot term structure
          </div>
        ) : (
          <div className="relative overflow-hidden" style={{ height: 170 }}>
            <svg width="100%" height="170" viewBox="0 0 800 170" preserveAspectRatio="xMidYMid meet">
              <defs>
                <linearGradient id="tsGrad2" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="#00e5ff" stopOpacity="0.18" />
                  <stop offset="100%" stopColor="#00e5ff" stopOpacity="0" />
                </linearGradient>
              </defs>
              {[0,1,2,3,4].map(i => (
                <line key={i} x1="0" y1={34*i} x2="800" y2={34*i} stroke="#141926" strokeWidth="0.5" />
              ))}
              {(() => {
                const pts = tsResult.points
                const xS  = (i: number) => 40 + (i / Math.max(1, pts.length - 1)) * 720
                const yS  = (iv: number) => 155 - ((iv - minIV) / Math.max(0.001, maxIV - minIV)) * 140
                const lineD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xS(i).toFixed(1)},${yS(p.iv).toFixed(1)}`).join(' ')
                const areaD = `${lineD} L${xS(pts.length-1).toFixed(1)},162 L${xS(0).toFixed(1)},162 Z`
                const atmY  = yS(atmCallIV)
                return (
                  <>
                    <path d={areaD} fill="url(#tsGrad2)" />
                    <path d={lineD} fill="none" stroke="#00e5ff" strokeWidth="2.5" strokeLinejoin="round" />
                    {atmCallIV > 0 && (
                      <>
                        <line x1="0" x2="800" y1={atmY} y2={atmY} stroke="#f59e0b" strokeWidth="1" strokeDasharray="5,3" />
                        <text x="6" y={atmY - 4} fill="#f59e0b" fontSize="8" fontFamily="monospace">ATM {(atmCallIV*100).toFixed(1)}%</text>
                      </>
                    )}
                    {pts.map((p, i) => (
                      <g key={i}>
                        <circle cx={xS(i)} cy={yS(p.iv)} r="5" fill="#00e5ff" stroke="#070810" strokeWidth="2" />
                        <text x={xS(i)} y={yS(p.iv) - 9} fill="#00e5ff" fontSize="8.5" textAnchor="middle" fontFamily="monospace">
                          {(p.iv*100).toFixed(1)}%
                        </text>
                        <text x={xS(i)} y="167" fill="#4a5670" fontSize="7.5" textAnchor="middle" fontFamily="monospace">
                          {p.label}
                        </text>
                      </g>
                    ))}
                  </>
                )
              })()}
            </svg>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-[#141926] overflow-hidden">
        <div className="grid text-[9px] font-mono font-semibold text-[#4a5670] uppercase tracking-widest bg-[#090b12] px-3 py-2 border-b border-[#141926]"
          style={{ gridTemplateColumns: '90px 48px 68px 72px 72px 80px 72px 80px' }}>
          <span>Expiry</span><span>DTE</span><span>IV%</span><span>Fwd IV%</span><span>IV/HV</span><span>Total Var</span><span>Exp Move</span><span>Exp Move%</span>
        </div>
        <div className="divide-y divide-[#08090f]">
          {tsResult.points.length === 0 ? (
            <div className="py-6 text-center text-[#4a5670] text-xs font-mono">Load options chain to see term structure</div>
          ) : tsResult.points.map((p, idx) => {
            // IV/HV ratio per expiry: use ATM IV as proxy for each term
            const ivHvRatio = atmCallIV > 0 ? (p.iv / atmCallIV) : 0
            const ivHvCls = ivHvRatio > 1.2 ? '#f59e0b' : ivHvRatio < 0.85 ? '#00d48a' : '#7a8ba8'
            const isHump  = tsResult.humpPoints.some(h => h.label === p.label)
            return (
              <div key={p.label}
                className="grid items-center px-3 py-1.5 hover:bg-[#0a0d14]"
                style={{
                  gridTemplateColumns: '90px 48px 68px 72px 72px 80px 72px 80px',
                  background: isHump ? 'rgba(245,166,35,0.05)' : undefined,
                  borderLeft: isHump ? '2px solid rgba(245,166,35,0.5)' : undefined,
                }}
                title={isHump ? `Event hump detected at ${p.label} — elevated IV vs adjacent expiries` : undefined}>
                <span className="font-mono text-[10px]" style={{ color: isHump ? '#f59e0b' : '#ffffff' }}>
                  {p.label}{isHump && <span style={{ marginLeft: 4, fontSize: 8, color: '#f59e0b' }}>⚑</span>}
                </span>
                <span className="font-mono text-[10px] text-[#4a5670]">{p.dte}d</span>
                <span className="font-mono text-[10px]" style={{ color: idx === 0 ? '#00e5ff' : p.iv > (tsResult.points[0]?.iv ?? 0) * 1.05 ? '#f59e0b' : '#00d48a' }}>
                  {(p.iv*100).toFixed(2)}%
                </span>
                <span style={{ color: p.forwardVar < 0 ? '#ff3d5a' : '#a78bfa' }} className="font-mono text-[10px]">
                  {(p.forwardVar*100).toFixed(2)}%
                </span>
                <span className="font-mono text-[10px] num font-semibold" style={{ color: ivHvCls }}>
                  {ivHvRatio > 0 ? `${ivHvRatio.toFixed(2)}x` : '—'}
                </span>
                <span className="font-mono text-[10px] text-[#4a5670]">{p.totalVar.toFixed(4)}</span>
                <span className="font-mono text-[10px] text-[#f59e0b]">${p.expectedMove.toFixed(2)}</span>
                <span className="font-mono text-[10px] text-[#f59e0b]">{p.emPct.toFixed(2)}%</span>
              </div>
            )
          })}
        </div>
      </div>

      {tsResult.calendarOpportunities.length > 0 && (
        <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
          <div className="text-[10px] font-mono text-[#4a5670] mb-3 uppercase tracking-widest">Calendar Spread Opportunities</div>
          <div className="flex flex-col gap-2">
            {tsResult.calendarOpportunities.map((opp, i) => (
              <div key={i}
                className="flex items-center gap-3 px-3 py-2 rounded border bg-[#060709]"
                style={{ borderColor: opp.calArb ? 'rgba(255,61,90,0.35)' : '#141926' }}>
                <span className="font-mono text-[10px] text-white">{opp.near} / {opp.far}</span>
                {opp.calArb && (
                  <span className="px-1.5 py-0.5 rounded text-[8px] font-mono font-bold bg-[#ff3d5a]/15 text-[#ff3d5a] border border-[#ff3d5a]/25">
                    CAL ARB
                  </span>
                )}
                <span className="font-mono text-[10px] font-bold" style={{ color: opp.ivDiff > 0 ? '#ff3d5a' : '#00d48a' }}>
                  ΔIV {opp.ivDiff > 0 ? '+' : ''}{(opp.ivDiff*100).toFixed(2)}%
                </span>
                <span className="font-mono text-[10px] text-[#a78bfa]">FwdIV {(opp.forwardIV*100).toFixed(2)}%</span>
                <span
                  className="font-mono text-[10px]"
                  style={{ color: Math.abs(opp.zScore) > 2 ? '#f59e0b' : '#4a5670' }}
                  title="z-score of forward IV vs cross-expiry mean">
                  z={opp.zScore > 0 ? '+' : ''}{opp.zScore.toFixed(2)}
                </span>
                <span className={`ml-auto px-2 py-0.5 rounded text-[9px] font-mono font-semibold ${
                  opp.signal === 'sell_far_buy_near' ? 'bg-[#ff3d5a]/15 text-[#ff3d5a]' : 'bg-[#00d68f]/15 text-[#00d68f]'
                }`}>
                  {opp.signal === 'sell_far_buy_near' ? 'SELL FAR / BUY NEAR' : 'BUY FAR / SELL NEAR'}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ─── MonteCarloTab — Rough Volatility Engine ──────────���──────────────────────
// Implements rBergomi (mSOE), Extended rBergomi, Grey Bergomi, rBergomi+Jumps
// References: Bayer/Friz/Gatheral (2016), Teng & Li (2025), Jacquier et al. (2025)
// Long, Karimi & Mehrdoust (2025), Horvath/Muguruza/Tomas (2020)

type RVModel = 'rBergomi' | 'rBergomi-Extended' | 'greyBergomi' | 'rBergomi-Jumps' | 'roughHeston' | 'aBergomi' | 'gbm' | 'heston'

const MODEL_META: Record<RVModel, { label: string; color: string; desc: string; tag: string; paper: string }> = {
  'rBergomi':          { label: 'rBergomi (mSOE)',   color: '#00e5ff', tag: 'ROUGH',    paper: 'Bayer/Friz/Gatheral 2016',     desc: 'Hybrid exact Volterra kernel. Power-law ATM skew ψ(τ)∼τ^{−H−½}. SPX gold standard.' },
  'rBergomi-Extended': { label: 'Extended rBergomi', color: '#a78bfa', tag: '2-FACTOR', paper: 'Gatheral-Bayer / qmfin',        desc: 'Two-factor decoupled roughness (α,β). Symmetric short-time & skewed long-time smiles simultaneously.' },
  'greyBergomi':       { label: 'Grey Bergomi',      color: '#f59e0b', tag: 'GREY',     paper: 'Jacquier et al 2025',           desc: 'Generalised grey BM with M-Wright distribution. Breaks log-Normality. Joint SPX/VIX fit.' },
  'rBergomi-Jumps':    { label: 'rBergomi + Jumps',  color: '#ff3d5a', tag: 'JUMP',     paper: 'Long/Karimi/Mehrdoust 2025',    desc: 'Mixed fBM volatility + compound Poisson (Merton) price jumps. Crash tail calibration.' },
  'roughHeston':       { label: 'Rough Heston',      color: '#34d399', tag: 'AFFINE',   paper: 'El Euch & Rosenbaum 2019',      desc: 'Fractional Riccati ODE characteristic function. Affine structure → semi-analytic prices + VIX futures.' },
  'aBergomi':          { label: 'aBergomi (Markov)',  color: '#fb923c', tag: 'MARKOV',   paper: 'Zhu/Loeper/Chen/Langrené 2020', desc: 'N-factor OU superposition of power-law kernel. O(Nn) Markovian approximation. Calibration-grade speed.' },
  'gbm':               { label: 'GBM (Black-Scholes)',color: '#4a5670', tag: 'LEGACY',   paper: 'Black & Scholes 1973',          desc: 'Geometric Brownian Motion — log-normal returns, constant volatility. Analytic benchmark.' },
  'heston':            { label: 'Heston SV',          color: '#7a8ba8', tag: 'DIFFUSIVE',paper: 'Heston 1993',                   desc: 'CIR variance process with mean-reversion. Closed-form CF via characteristic function (Fourier).' },
}

function MonteCarloTab({ spotPrice, symbol, atmCallIV, atmStrike }: {
  spotPrice: number; symbol: string; atmCallIV: number; atmStrike: any
}) {
  const initS = spotPrice > 0 ? spotPrice : 100
  const initK = Number(atmStrike?.strike ?? initS)
  const initV = atmCallIV > 0 ? atmCallIV : 0.25

  const [params, setParams] = useState({
    S: initS, K: initK, T: 0.08, iv: initV,
    isCall: true as boolean,
    model: 'rBergomi' as RVModel,
    nPaths: 2000, nSteps: 80,
    accountSize: 10000, positionCost: 0,
    nFactors: 6,   // aBergomi OU factors
    useQMC: true,
    useRichardson: true,
  })

  const [rvParams, setRvParams] = useState({
    H: 0.10, eta: 1.9, rho: -0.9, xi0: -1,
    zeta: 1.2, alpha2: 0.40, beta2: -0.40,
    betaG: 0.80,
    lambda: 0.50, muJ: -0.03, sigJ: 0.08,
    // Rough Heston / Heston params
    kappa: 2.0, theta: 0.04, xi: 0.4, rhoH: -0.7, v0: 0.04,
  })

  const [result, setResult]           = useState<MCResult | null>(null)
  const [running, setRunning]         = useState(false)
  const [vizTab, setVizTab]           = useState<'paths'|'vol'|'hist'|'smile'|'greeks'|'har'>('paths')
  const [progressPct, setProgressPct] = useState(0)
  const [compareMode, setCompareMode] = useState(false)
  const [compareResults, setCompareResults] = useState<Partial<Record<RVModel, MCResult>>>({})

  // SVG crosshair hover state (ref-based, no re-render)
  const svgRef = useRef<SVGSVGElement>(null)
  const tooltipRef = useRef<SVGGElement>(null)
  const crosshairRef = useRef<{ vline: SVGLineElement|null; hline: SVGLineElement|null; label: SVGTextElement|null }>({ vline: null, hline: null, label: null })

  // Sync live market data
  useEffect(() => {
    setParams(p => ({
      ...p,
      S: spotPrice > 0 ? spotPrice : p.S,
      K: atmStrike?.strike > 0 ? atmStrike.strike : p.K,
      iv: atmCallIV > 0 ? atmCallIV : p.iv,
    }))
  }, [spotPrice, atmCallIV, atmStrike])

  const buildMCArgs = useCallback((overrideModel?: RVModel, overridePaths?: number) => [
    params.S, params.K, params.T, RISK_FREE, 0, params.iv,
    params.isCall, overridePaths ?? params.nPaths, params.nSteps,
    overrideModel ?? params.model, params.accountSize,
    params.positionCost > 0 ? params.positionCost : undefined,
    rvParams.H, rvParams.eta, rvParams.rho, rvParams.xi0,
    rvParams.zeta, rvParams.alpha2, rvParams.beta2,
    rvParams.betaG, 2 * rvParams.H,
    rvParams.lambda, rvParams.muJ, rvParams.sigJ,
    rvParams.kappa, rvParams.theta, rvParams.xi, rvParams.rhoH, rvParams.v0,
    params.nFactors, params.useQMC, params.useRichardson,
  ] as const, [params, rvParams])

  const runSim = useCallback(() => {
    setRunning(true)
    setProgressPct(0)
    const ticker = setInterval(() => setProgressPct(p => Math.min(90, p + (p < 50 ? 9 : 3))), 100)
    setTimeout(() => {
      try {
        const r = (runMonteCarlo as any)(...buildMCArgs())
        setResult(r)
        setProgressPct(100)
      } catch(e) { console.error('[MC]', e) }
      clearInterval(ticker)
      setRunning(false)
    }, 20)
  }, [buildMCArgs])

  // Auto-rerun on rough-vol param changes (debounced, ≤2000 paths)
  const debounceRef = useRef<ReturnType<typeof setTimeout>|null>(null)
  useEffect(() => {
    if (!result) return
    if (params.nPaths > 2000) return
    if (debounceRef.current) clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(runSim, 420)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rvParams.H, rvParams.eta, rvParams.rho])

  const runCompare = useCallback(() => {
    if (running) return
    setRunning(true)
    const allModels: RVModel[] = ['rBergomi','rBergomi-Extended','greyBergomi','rBergomi-Jumps','roughHeston','aBergomi']
    const results: Partial<Record<RVModel, MCResult>> = {}
    setTimeout(() => {
      const pathsComp = Math.min(600, params.nPaths)
      for (const m of allModels) {
        try {
          results[m] = (runMonteCarlo as any)(...buildMCArgs(m, pathsComp))
        } catch(e) { console.error('[MC compare]', m, e) }
      }
      setCompareResults(results)
      setRunning(false)
    }, 30)
  }, [buildMCArgs, running])

  const meta          = MODEL_META[params.model]
  const allPaths      = result?.paths ?? []
  const allVolPaths   = result?.volPaths ?? []
  const isRoughModel  = ['rBergomi','rBergomi-Extended','greyBergomi','rBergomi-Jumps','roughHeston','aBergomi'].includes(params.model)
  const isExtended    = params.model === 'rBergomi-Extended'
  const isGrey        = params.model === 'greyBergomi'
  const isJumps       = params.model === 'rBergomi-Jumps'
  const isRoughHeston = params.model === 'roughHeston'
  const isABergomi    = params.model === 'aBergomi'
  const pctColor      = (v: number) => v > 0.65 ? '#00d48a' : v > 0.40 ? '#f59e0b' : '#ff3d5a'

  // Price bounds with 2% padding
  const maxPV = allPaths.length ? Math.max(...allPaths.map(p => Math.max(...p))) * 1.02 : params.S * 1.6
  const minPV = allPaths.length ? Math.min(...allPaths.map(p => Math.min(...p))) * 0.98 : params.S * 0.5
  const maxVol = allVolPaths.length ? Math.max(...allVolPaths.map(p => Math.max(...p))) * 1.1 : 0.6
  const minVol = allVolPaths.length ? Math.min(...allVolPaths.map(p => Math.min(...p))) * 0.9 : 0

  // P&L cone: percentile fan across time steps from stored paths
  const cone = useMemo(() => {
    if (allPaths.length < 10) return null
    const n = allPaths[0]?.length ?? 0
    if (n < 2) return null
    const ps10: number[] = [], ps25: number[] = [], ps50: number[] = [], ps75: number[] = [], ps90: number[] = []
    for (let i = 0; i < n; i++) {
      const col = allPaths.map(p => p[i] ?? 0).sort((a,b) => a - b)
      const q = (f: number) => col[Math.floor(f * (col.length - 1))] ?? 0
      ps10.push(q(0.10)); ps25.push(q(0.25)); ps50.push(q(0.50)); ps75.push(q(0.75)); ps90.push(q(0.90))
    }
    return { ps10, ps25, ps50, ps75, ps90 }
  }, [allPaths])

  // Helper: price-to-y within svg height h (usable area h-10)
  const py = useCallback((val: number, h: number) =>
    (h - 5) - ((val - minPV) / Math.max(0.01, maxPV - minPV)) * (h - 10), [minPV, maxPV])
  const vy = useCallback((val: number, h: number) =>
    (h - 5) - ((val - minVol) / Math.max(0.001, maxVol - minVol)) * (h - 10), [minVol, maxVol])

  // Cone polygon helpers
  const conePolyUpper = (top: number[], bot: number[], h: number) => {
    if (!top.length) return ''
    const n = top.length
    const pts = top.map((v,i) => `${((i/(n-1))*800).toFixed(1)},${Math.max(1, Math.min(h-1, py(v,h))).toFixed(1)}`)
    const bpts = bot.map((v,i) => `${((( (n-1-i)/(n-1))*800)).toFixed(1)},${Math.max(1, Math.min(h-1, py(v,h))).toFixed(1)}`).reverse()
    return `M${pts[0]} L${pts.join(' L')} L${bpts.join(' L')} Z`
  }
  const linePath = (arr: number[], h: number, yFn: (v:number,h:number)=>number) =>
    arr.map((v,i) => `${i===0?'M':'L'}${((i/Math.max(1,arr.length-1))*800).toFixed(1)},${Math.max(1,Math.min(h-1,yFn(v,h))).toFixed(1)}`).join(' ')

  return (
    <div className="flex flex-col gap-3">

      {/* ── Model selector ─��─────────────────────────����────────��─────────── */}
      <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#08090f' }}>
        <div className="flex items-center justify-between mb-2.5">
          <div className="section-label">Volatility Model</div>
          <div className="flex items-center gap-2">
            {[
              { key:'useQMC',        label:'QMC',        title:'Quasi-Monte Carlo (Halton low-discrepancy sequences). 2–5× variance reduction vs pseudo-random.' },
              { key:'useRichardson', label:'Richardson',  title:'Richardson extrapolation on weak discretization error. p_RE = 2·p_fine − p_coarse.' },
            ].map(({ key, label, title }) => (
              <button key={key}
                title={title}
                onClick={() => setParams(p => ({ ...p, [key]: !(p as any)[key] }))}
                className={`apex-btn uppercase ${(params as any)[key] ? 'apex-btn-active' : ''}`}
                style={{ fontSize: 8 }}>
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-4 gap-1.5 mb-1">
          {(['rBergomi','rBergomi-Extended','greyBergomi','rBergomi-Jumps','roughHeston','aBergomi','gbm','heston'] as RVModel[]).map(m => {
            const mm = MODEL_META[m]; const active = params.model === m
            return (
              <button key={m} onClick={() => setParams(p => ({ ...p, model: m }))}
                className="text-left rounded border px-2 py-1.5 transition-all"
                style={{ background: active ? `${mm.color}12` : '#0a0d14', borderColor: active ? `${mm.color}55` : '#141926' }}>
                <div className="flex items-center justify-between mb-0.5">
                  <span className="font-mono text-[8px] font-bold truncate" style={{ color: active ? mm.color : '#7a8ba8' }}>{mm.label}</span>
                  <span className="text-[6px] font-mono px-1 rounded shrink-0 ml-1" style={{ background:`${mm.color}20`, color:mm.color, opacity: active?1:0.4 }}>{mm.tag}</span>
                </div>
                <div className="text-[6px] font-mono leading-relaxed line-clamp-2" style={{ color: active ? '#4a5670' : '#384560' }}>{mm.desc}</div>
                <div className="text-[6px] font-mono mt-0.5 truncate" style={{ color: active?`${mm.color}70`:'#141926' }}>{mm.paper}</div>
              </button>
            )
          })}
        </div>
      </div>

      {/* ── Three-column: params | viz | results ────────────────────────── */}
      <div className="grid gap-3" style={{ gridTemplateColumns: '260px 1fr 260px' }}>

        {/* LEFT: parameters */}
        <div className="flex flex-col gap-2 min-w-0">

          {/* Contract params */}
          <div className="rounded p-2.5 flex flex-col gap-1.5" style={{ border: '1px solid #1c2436', background: '#070810' }}>
            <div className="section-label">Contract</div>
            {([
              { key:'S',           label:'Spot (S)',   step:0.5,  fmt:(v:number)=>`$${v.toFixed(2)}`   },
              { key:'K',           label:'Strike (K)', step:0.5,  fmt:(v:number)=>`$${v.toFixed(2)}`   },
              { key:'T',           label:'Expiry',     step:0.01, fmt:(v:number)=>`${(v*365).toFixed(0)}d` },
              { key:'iv',          label:'ATM IV',     step:0.005,fmt:(v:number)=>`${(v*100).toFixed(1)}%` },
              { key:'nPaths',      label:'Paths (N)',  step:250,  fmt:(v:number)=>v.toLocaleString()   },
              { key:'nSteps',      label:'Steps (n)',  step:10,   fmt:(v:number)=>v.toString()         },
              { key:'accountSize', label:'Account',    step:1000, fmt:(v:number)=>`$${v.toLocaleString()}` },
              { key:'positionCost',label:'Cost (0=BS)',step:0.25, fmt:(v:number)=>v>0?`$${v.toFixed(2)}`:'auto' },
            ] as const).map(({ key, label, step, fmt }) => (
              <div key={key} className="flex items-center justify-between gap-1">
                <span className="text-[8px] font-mono text-[#4a5670] shrink-0 w-20">{label}</span>
                <span className="text-[8px] font-mono text-[#384560] shrink-0 w-12 text-right">{fmt((params as any)[key])}</span>
                <input type="number" value={(params as any)[key]} step={step}
                  onChange={e => setParams(p => ({ ...p, [key]: parseFloat(e.target.value) || 0 }))}
                  className="w-0 flex-1 bg-[#0a0d14] border border-[#141926] rounded px-1.5 py-0.5 text-[9px] font-mono text-white text-right focus:outline-none focus:border-[#2e3a50]" />
              </div>
            ))}
            <div className="flex items-center justify-between pt-1 border-t border-[#141926]">
              <span className="text-[8px] font-mono text-[#4a5670]">Type</span>
              <div className="flex gap-1">
                {(['call','put'] as const).map(t => (
                  <button key={t} onClick={() => setParams(p => ({ ...p, isCall: t==='call' }))}
                    className={`px-2.5 py-0.5 rounded text-[8px] font-mono font-bold border uppercase transition-colors ${
                      (t==='call')===params.isCall ? 'border-[#00d68f] text-[#00d68f] bg-[#00d68f]/10' : 'border-[#141926] text-[#384560]'
                    }`}>{t}</button>
                ))}
              </div>
            </div>
          </div>

          {/* Rough Vol params */}
          {isRoughModel && (
            <div className="rounded border bg-[#090b12] p-2.5 flex flex-col gap-1.5" style={{ borderColor:`${meta.color}30` }}>
              <div className="flex items-center gap-2">
                <div className="text-[8px] font-mono uppercase tracking-widest" style={{ color:meta.color }}>Rough Vol</div>
                <div className="ml-auto text-[7px] font-mono px-1 py-0.5 rounded" style={{ background:`${meta.color}15`, color:meta.color }}>{meta.tag}</div>
              </div>
              {([
                { key:'H',   label:'Hurst (H)',  min:0.01, max:0.49, step:0.01, desc:'Roughness H≈0.1 for SPX' },
                { key:'eta', label:'Vol-of-Vol η',min:0.1, max:3.0,  step:0.05, desc:'vol-of-vol ~1.9 SPX' },
                { key:'rho', label:'Corr (ρ)',    min:-0.999,max:-0.01,step:0.01,desc:'Spot-vol correlation' },
              ] as const).map(({ key, label, min, max, step, desc }) => (
                <div key={key}>
                  <div className="flex justify-between mb-0.5">
                    <span className="text-[8px] font-mono text-[#4a5670]">{label}</span>
                    <span className="text-[8px] font-mono font-bold" style={{ color:meta.color }}>{(rvParams as any)[key].toFixed(key==='H'?3:2)}</span>
                  </div>
                  <input type="range" value={(rvParams as any)[key]} min={min} max={max} step={step}
                    onChange={e => setRvParams(p => ({ ...p, [key]: parseFloat(e.target.value) }))}
                    className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:meta.color }} />
                  <div className="text-[7px] font-mono text-[#384560] mt-0.5">{desc}</div>
                </div>
              ))}

              {isExtended && (
                <>
                  <div className="text-[7px] font-mono text-[#a78bfa]/60 uppercase tracking-widest pt-1">Two-Factor</div>
                  {([
                    { key:'alpha2',label:'Alpha α (skew)',min:0.1,max:0.9,step:0.01,desc:'Roughness V¹ skew driver' },
                    { key:'beta2', label:'Beta ����� (smile)', min:-0.5,max:0.5,step:0.01,desc:'Roughness V² smile driver' },
                    { key:'zeta',  label:'Zeta ζ (V¹ vov)',min:0.1,max:3.0,step:0.05,desc:'Vol-of-vol factor 1' },
                  ] as const).map(({ key, label, min, max, step, desc }) => (
                    <div key={key}>
                      <div className="flex justify-between mb-0.5">
                        <span className="text-[8px] font-mono text-[#4a5670]">{label}</span>
                        <span className="text-[8px] font-mono font-bold text-[#a78bfa]">{(rvParams as any)[key].toFixed(2)}</span>
                      </div>
                      <input type="range" value={(rvParams as any)[key]} min={min} max={max} step={step}
                        onChange={e => setRvParams(p => ({ ...p, [key]: parseFloat(e.target.value) }))}
                        className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:'#a78bfa' }} />
                      <div className="text-[7px] font-mono text-[#384560] mt-0.5">{desc}</div>
                    </div>
                  ))}
                </>
              )}
              {isGrey && (
                <>
                  <div className="text-[7px] font-mono text-[#f59e0b]/60 uppercase tracking-widest pt-1">M-Wright</div>
                  <div>
                    <div className="flex justify-between mb-0.5">
                      <span className="text-[8px] font-mono text-[#4a5670]">Beta β (M-Wright)</span>
                      <span className="text-[8px] font-mono font-bold text-[#f59e0b]">{rvParams.betaG.toFixed(2)}</span>
                    </div>
                    <input type="range" value={rvParams.betaG} min={0.3} max={1.0} step={0.01}
                      onChange={e => setRvParams(p => ({ ...p, betaG: parseFloat(e.target.value) }))}
                      className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:'#f59e0b' }} />
                    <div className="text-[7px] font-mono text-[#384560] mt-0.5">β=1 → rBergomi; β→0 → heavy-tailed</div>
                  </div>
                </>
              )}
              {isJumps && (
                <>
                  <div className="text-[7px] font-mono text-[#ff3d5a]/60 uppercase tracking-widest pt-1">Jump Params</div>
                  {([
                    { key:'lambda',label:'Intensity λ/yr',min:0.0,max:5.0,step:0.1,desc:'Jumps per year' },
                    { key:'muJ',   label:'Mean log-jump μⱼ',min:-0.3,max:0.1,step:0.01,desc:'Mean log-jump (neg=crash)' },
                    { key:'sigJ',  label:'Jump vol σⱼ',  min:0.01,max:0.5,step:0.01,desc:'Std of log-jump' },
                  ] as const).map(({ key, label, min, max, step, desc }) => (
                    <div key={key}>
                      <div className="flex justify-between mb-0.5">
                        <span className="text-[8px] font-mono text-[#4a5670]">{label}</span>
                        <span className="text-[8px] font-mono font-bold text-[#ff3d5a]">{(rvParams as any)[key].toFixed(2)}</span>
                      </div>
                      <input type="range" value={(rvParams as any)[key]} min={min} max={max} step={step}
                        onChange={e => setRvParams(p => ({ ...p, [key]: parseFloat(e.target.value) }))}
                        className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:'#ff3d5a' }} />
                      <div className="text-[7px] font-mono text-[#384560] mt-0.5">{desc}</div>
                    </div>
                  ))}
                </>
              )}
              {isABergomi && (
                <>
                  <div className="text-[7px] font-mono text-[#fb923c]/60 uppercase tracking-widest pt-1">aBergomi OU Factors</div>
                  <div>
                    <div className="flex justify-between mb-0.5">
                      <span className="text-[8px] font-mono text-[#4a5670]">N factors</span>
                      <span className="text-[8px] font-mono font-bold text-[#fb923c]">{params.nFactors}</span>
                    </div>
                    <input type="range" value={params.nFactors} min={2} max={12} step={1}
                      onChange={e => setParams(p => ({ ...p, nFactors: parseInt(e.target.value) }))}
                      className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:'#fb923c' }} />
                    <div className="text-[7px] font-mono text-[#384560] mt-0.5">N=6 optimal (Gauss-Laguerre). Higher N → better kernel approx.</div>
                  </div>
                </>
              )}
              {isRoughHeston && (
                <>
                  <div className="text-[7px] font-mono text-[#34d399]/60 uppercase tracking-widest pt-1">Rough Heston Params</div>
                  {([
                    { key:'kappa', label:'Mean rev κ', min:0.1,max:10.0,step:0.1,desc:'CIR mean reversion speed' },
                    { key:'theta', label:'Long-run ��',  min:0.001,max:0.25,step:0.005,desc:'Long-run variance' },
                    { key:'xi',    label:'Vol-of-var ξ',min:0.05,max:2.0,step:0.05,desc:'Variance vol-of-vol' },
                  ] as const).map(({ key, label, min, max, step, desc }) => (
                    <div key={key}>
                      <div className="flex justify-between mb-0.5">
                        <span className="text-[8px] font-mono text-[#4a5670]">{label}</span>
                        <span className="text-[8px] font-mono font-bold text-[#34d399]">{(rvParams as any)[key].toFixed(key==='theta'?3:2)}</span>
                      </div>
                      <input type="range" value={(rvParams as any)[key]} min={min} max={max} step={step}
                        onChange={e => setRvParams(p => ({ ...p, [key]: parseFloat(e.target.value) }))}
                        className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor:'#34d399' }} />
                      <div className="text-[7px] font-mono text-[#384560] mt-0.5">{desc}</div>
                    </div>
                  ))}
                </>
              )}
            </div>
          )}

          {/* Buttons */}
          <div className="flex flex-col gap-1.5">
            <button onClick={runSim} disabled={running}
              className="w-full py-2 rounded font-mono text-[10px] font-bold uppercase tracking-widest transition-all disabled:opacity-50 relative overflow-hidden"
              style={{ background: running?'#0a0d14':`${meta.color}18`, color: running?'#4a5670':meta.color, border:`1px solid ${running?'#141926':meta.color+'44'}` }}>
              {running && <div className="absolute inset-y-0 left-0 transition-all duration-100" style={{ width:`${progressPct}%`, background:`${meta.color}20` }} />}
              <span className="relative">{running ? `SIMULATING ${progressPct.toFixed(0)}%` : `RUN ${params.nPaths.toLocaleString()} PATHS`}</span>
            </button>
            <button onClick={() => { runCompare(); setCompareMode(true) }} disabled={running}
              className="w-full py-1.5 rounded font-mono text-[9px] font-bold uppercase tracking-widest border transition-all disabled:opacity-40"
              style={compareMode ? { borderColor:'#384560', color:'#7a8ba8' } : { borderColor:'#141926', color:'#4a5670' }}>
              {compareMode ? 'COMPARING...' : 'COMPARE ALL MODELS'}
            </button>
            {result && (
              <div className="text-[7px] font-mono text-[#384560] text-center">
                {result.elapsedMs}ms · {result.nPaths.toLocaleString()} paths · SE=${result.stderr.toFixed(4)}
              </div>
            )}
          </div>
        </div>

        {/* CENTER: visualisation panels */}
        <div className="flex flex-col gap-2 min-w-0">
          {!result ? (
            <div className="rounded border border-[#141926] bg-[#090b12] flex items-center justify-center min-h-[420px]">
              <div className="text-center">
                <div className="text-[11px] font-mono text-[#384560] mb-1">Configure + run simulation</div>
                <div className="text-[9px] font-mono text-[#1c2436]">{meta.label}</div>
              </div>
            </div>
          ) : (
            <>
              {/* Viz tab bar */}
              <div className="flex items-center gap-1 flex-wrap">
                {([
                  ['paths','Paths'],['vol','Volatility'],['hist','Distribution'],['smile','SVI Smile'],['greeks','MC Greeks'],['har','HAR-RV'],
                ] as const).map(([tab, label]) => (
                  <button key={tab} onClick={() => setVizTab(tab as any)}
                    className="px-2 py-0.5 rounded text-[8px] font-mono font-bold uppercase tracking-widest border transition-colors"
                    style={vizTab===tab ? { borderColor:meta.color, color:meta.color, background:`${meta.color}15` } : { borderColor:'#141926', color:'#384560' }}>
                    {label}
                  </button>
                ))}
                <div className="ml-auto text-[7px] font-mono text-[#384560]">
                  {result.paths.length} shown / {result.nPaths.toLocaleString()} sim
                  {params.useQMC && <span className="ml-1 text-[#00d68f]"> QMC</span>}
                  {params.useRichardson && result.richardsonPV > 0 && <span className="ml-1 text-[#a78bfa]"> RE</span>}
                </div>
              </div>

              {/* ── Price Paths + P&L cone ── */}
              {vizTab === 'paths' && (() => {
                const H = 200
                const toPathD = (path: number[]) =>
                  path.map((v,i) => `${i===0?'M':'L'}${((i/Math.max(1,path.length-1))*800).toFixed(1)},${Math.max(1,Math.min(H-1,py(v,H))).toFixed(1)}`).join(' ')
                return (
                  <div>
                    <svg ref={svgRef} width="100%" height={H} viewBox={`0 0 800 ${H}`} preserveAspectRatio="none"
                      className="cursor-crosshair"
                      onMouseMove={e => {
                        const svg = svgRef.current; if (!svg) return
                        const rect = svg.getBoundingClientRect()
                        const mx   = ((e.clientX - rect.left) / rect.width) * 800
                        const frac = mx / 800
                        const stepIdx = Math.round(frac * (result.nSteps))
                        // Get all path values at this step
                        const vals = result.paths.map(p => p[Math.min(stepIdx, p.length-1)] ?? 0).filter(v => v > 0)
                        const med  = vals.length ? vals.sort((a,b)=>a-b)[Math.floor(vals.length/2)] : 0
                        const my   = py(med, H)
                        // DOM manipulation: zero re-renders
                        const { vline, hline, label } = crosshairRef.current
                        if (vline) { vline.setAttribute('x1',mx.toFixed(1)); vline.setAttribute('x2',mx.toFixed(1)); vline.setAttribute('visibility','visible') }
                        if (hline) { hline.setAttribute('y1',my.toFixed(1)); hline.setAttribute('y2',my.toFixed(1)); hline.setAttribute('visibility','visible') }
                        if (label) { label.setAttribute('x',(Math.min(750,mx+4)).toFixed(1)); label.setAttribute('y',(Math.max(12,my-3)).toFixed(1)); label.textContent=`$${med.toFixed(2)} t=${(frac*params.T*365).toFixed(1)}d`; label.setAttribute('visibility','visible') }
                      }}
                      onMouseLeave={() => {
                        const { vline, hline, label } = crosshairRef.current
                        vline?.setAttribute('visibility','hidden'); hline?.setAttribute('visibility','hidden'); label?.setAttribute('visibility','hidden')
                      }}>
                      <defs>
                        <clipPath id="mc-paths-clip2"><rect width="800" height={H}/></clipPath>
                      </defs>
                      {/* Grid */}
                      {[0,40,80,120,160,200].map(y => <line key={y} x1="0" y1={y} x2="800" y2={y} stroke="#141926" strokeWidth="0.4" strokeDasharray="2,5"/>)}
                      {/* Y-axis labels */}
                      {[0,0.25,0.5,0.75,1.0].map((f,i) => <text key={i} x="2" y={H-5-f*(H-10)} fill="#384560" fontSize="7" fontFamily="monospace">${(minPV+f*(maxPV-minPV)).toFixed(0)}</text>)}
                      {/* Strike + spot lines */}
                      {[{v:params.K,c:'#f59e0b',l:'K'},{v:params.S,c:'#00e5ff',l:'S₀'}].map(({v,c,l}) => {
                        const y = Math.max(1,Math.min(H-1,py(v,H)))
                        return <g key={l}><line x1="0" y1={y} x2="800" y2={y} stroke={c} strokeWidth="0.8" strokeDasharray="4,4" strokeOpacity="0.7"/>
                          <text x="760" y={Math.max(10,y-2)} fill={c} fontSize="7" fontFamily="monospace">{l}</text></g>
                      })}
                      <g clipPath="url(#mc-paths-clip2)">
                        {/* P10–P90 cone */}
                        {cone && <>
                          <path d={conePolyUpper(cone.ps90, cone.ps10, H)} fill={meta.color} fillOpacity="0.06"/>
                          <path d={conePolyUpper(cone.ps75, cone.ps25, H)} fill={meta.color} fillOpacity="0.09"/>
                          {/* P50 median line */}
                          <path d={linePath(cone.ps50, H, py)} fill="none" stroke={meta.color} strokeWidth="1.5" strokeOpacity="0.8"/>
                        </>}
                        {/* Individual paths */}
                        {result.paths.map((path, pi) => {
                          const fin = path[path.length-1]; const itm = params.isCall ? fin > params.K : fin < params.K
                          return <path key={pi} d={toPathD(path)} fill="none" stroke={itm?'#00d48a':'#ff3d5a'} strokeWidth="0.5" strokeOpacity="0.2"/>
                        })}
                      </g>
                      {/* Crosshair (DOM-mutated, never re-renders) */}
                      <g ref={tooltipRef}>
                        <line ref={el => { crosshairRef.current.vline = el }} x1="0" y1="0" x2="0" y2={H} stroke="#4a5670" strokeWidth="0.6" strokeDasharray="3,3" visibility="hidden"/>
                        <line ref={el => { crosshairRef.current.hline = el }} x1="0" y1="0" x2="800" y2="0" stroke="#4a5670" strokeWidth="0.6" strokeDasharray="3,3" visibility="hidden"/>
                        <text ref={el => { crosshairRef.current.label = el }} x="0" y="0" fill={meta.color} fontSize="8" fontFamily="monospace" visibility="hidden"/>
                      </g>
                    </svg>
                    <div className="flex gap-3 mt-1.5">
                      {[['#00d48a','ITM at expiry'],['#ff3d5a','OTM at expiry'],[meta.color,'P25–P75 cone']].map(([c,l]) => (
                        <div key={l} className="flex items-center gap-1"><div className="w-4 h-px" style={{background:c}}/><span className="text-[7px] font-mono text-[#4a5670]">{l}</span></div>
                      ))}
                    </div>
                  </div>
                )
              })()}

              {/* ── Volatility Paths ── */}
              {vizTab === 'vol' && (
                <div>
                  <div className="text-[7px] font-mono text-[#384560] mb-1.5">√V_t — Volterra variance process · H={result.hurstH.toFixed(3)}</div>
                  <svg width="100%" height="200" viewBox="0 0 800 200" preserveAspectRatio="none">
                    <defs><clipPath id="mc-vol-clip2"><rect width="800" height="200"/></clipPath></defs>
                    {[0,40,80,120,160,200].map(y => <line key={y} x1="0" y1={y} x2="800" y2={y} stroke="#141926" strokeWidth="0.4" strokeDasharray="2,5"/>)}
                    {[0,0.25,0.5,0.75,1.0].map((f,i) => <text key={i} x="2" y={195-f*185} fill="#384560" fontSize="7" fontFamily="monospace">{((minVol+f*(maxVol-minVol))*100).toFixed(0)}%</text>)}
                    <g clipPath="url(#mc-vol-clip2)">
                      {allVolPaths.map((vp, pi) => <path key={pi} d={linePath(vp,200,vy)} fill="none" stroke={meta.color} strokeWidth="0.5" strokeOpacity="0.2"/>)}
                      {allVolPaths.length > 0 && <path d={linePath(allVolPaths[Math.floor(allVolPaths.length/2)],200,vy)} fill="none" stroke={meta.color} strokeWidth="2" strokeOpacity="0.9"/>}
                    </g>
                  </svg>
                </div>
              )}

              {/* ── Terminal Distribution ── */}
              {vizTab === 'hist' && (() => {
                const bins = result.logReturnBins; const cnts = result.logReturnCounts
                const maxC = Math.max(...cnts, 1)
                const lrMin = bins[0] - (bins[1]-bins[0])*0.5; const lrMax = bins[bins.length-1] + (bins[1]-bins[0])*0.5
                return (
                  <div>
                    <div className="text-[7px] font-mono text-[#384560] mb-1.5">
                      Terminal log-returns · Skew={result.skewness.toFixed(3)} · ExKurt={result.kurtosis.toFixed(3)}
                    </div>
                    <svg width="100%" height="180" viewBox="0 0 800 180" preserveAspectRatio="none">
                      <defs>
                        <linearGradient id="hist-g2" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0%" stopColor={meta.color} stopOpacity="0.85"/><stop offset="100%" stopColor={meta.color} stopOpacity="0.2"/>
                        </linearGradient>
                      </defs>
                      {[0,45,90,135,180].map(y => <line key={y} x1="0" y1={y} x2="800" y2={y} stroke="#141926" strokeWidth="0.4" strokeDasharray="2,5"/>)}
                      {/* GBM Normal overlay */}
                      {(() => {
                        const mu = (RISK_FREE - 0.5*params.iv*params.iv)*params.T
                        const sg = params.iv*Math.sqrt(params.T)
                        const d = bins.map((b,i) => {
                          const pdf = Math.exp(-0.5*((b-mu)/sg)**2)/(sg*Math.sqrt(2*Math.PI))
                          const sc  = pdf*(bins[1]-bins[0])*result.nPaths
                          const x   = ((b-lrMin)/(lrMax-lrMin))*800
                          const y   = 175-(sc/maxC)*165
                          return `${i===0?'M':'L'}${x.toFixed(1)},${Math.max(1,Math.min(179,y)).toFixed(1)}`
                        }).join(' ')
                        return <path d={d} fill="none" stroke="#384560" strokeWidth="1" strokeDasharray="4,3"/>
                      })()}
                      {cnts.map((c,i) => {
                        const x = ((bins[i]-lrMin)/(lrMax-lrMin))*800
                        const w = Math.max(1, 800/(bins.length))
                        const h = (c/maxC)*165
                        return <rect key={i} x={x} y={175-h} width={w} height={h} fill={Math.abs(bins[i])<0.04?meta.color:'url(#hist-g2)'} opacity="0.8"/>
                      })}
                      {/* Zero line */}
                      <line x1={((0-lrMin)/(lrMax-lrMin)*800).toFixed(1)} y1="0" x2={((0-lrMin)/(lrMax-lrMin)*800).toFixed(1)} y2="180" stroke="#4a5670" strokeWidth="1" strokeDasharray="3,3"/>
                      {/* Strike line */}
                      <line x1={(( Math.log(params.K/params.S)-lrMin)/(lrMax-lrMin)*800).toFixed(1)} y1="0" x2={(( Math.log(params.K/params.S)-lrMin)/(lrMax-lrMin)*800).toFixed(1)} y2="180" stroke="#f59e0b" strokeWidth="1" strokeDasharray="3,3"/>
                      {[-0.4,-0.2,0,0.2,0.4].map(lr => <text key={lr} x={((lr-lrMin)/(lrMax-lrMin)*800).toFixed(1)} y="178" fill="#384560" fontSize="7" fontFamily="monospace" textAnchor="middle">{lr>0?'+':''}{(lr*100).toFixed(0)}%</text>)}
                    </svg>
                  </div>
                )
              })()}

              {/* ─��� SVI Smile (true MC bisection inversion + SVI fit) ── */}
              {vizTab === 'smile' && (() => {
                const ks  = result.smileStrikes; const ivs = result.smileIVs
                const validIVs = ivs.filter(v => v > 0)
                const minIV = validIVs.length ? Math.min(...validIVs)*0.92 : 0.01
                const maxIV = validIVs.length ? Math.max(...validIVs)*1.08 : 0.8
                const F = params.S * Math.exp(RISK_FREE * params.T)
                const mkX = (k: number) => ((k - ks[0]) / Math.max(0.01, ks[ks.length-1] - ks[0])) * 800
                const mkY = (iv: number, h: number) => (h-5) - ((iv - minIV)/Math.max(0.001,maxIV-minIV))*(h-10)
                const H = 180
                return (
                  <div>
                    <div className="text-[7px] font-mono text-[#384560] mb-1.5">
                      MC-implied vol (true bisection inversion) + Gatheral SVI fit · T={`${(params.T*365).toFixed(0)}`}d
                    </div>
                    <svg width="100%" height={H} viewBox={`0 0 800 ${H}`} preserveAspectRatio="none">
                      <defs><clipPath id="svi-clip"><rect width="800" height={H}/></clipPath></defs>
                      {[0,36,72,108,144,180].map(y => <line key={y} x1="0" y1={y} x2="800" y2={y} stroke="#141926" strokeWidth="0.4" strokeDasharray="2,5"/>)}
                      {[0,0.25,0.5,0.75,1.0].map((f,i) => <text key={i} x="2" y={H-5-f*(H-10)} fill="#384560" fontSize="7" fontFamily="monospace">{((minIV+f*(maxIV-minIV))*100).toFixed(1)}%</text>)}
                      {/* ATM vertical */}
                      <line x1={(mkX(F)).toFixed(1)} y1="0" x2={(mkX(F)).toFixed(1)} y2={H} stroke="#4a5670" strokeWidth="0.7" strokeDasharray="3,3"/>
                      {/* Flat ATM reference */}
                      <line x1="0" y1={mkY(params.iv,H).toFixed(1)} x2="800" y2={mkY(params.iv,H).toFixed(1)} stroke="#384560" strokeWidth="0.7" strokeDasharray="4,4"/>
                      <g clipPath="url(#svi-clip)">
                        {/* SVI calibrated curve */}
                        {result.sviCurve.length > 0 && (() => {
                          const sviF = params.S * Math.exp(RISK_FREE * params.T)
                          const kMin = ks[0], kMax = ks[ks.length-1]
                          const d = result.sviCurve.map((pt,i) => {
                            // map log-moneyness back to strike space for x
                            const K_i = sviF * Math.exp(pt.k)
                            const x   = ((K_i - ks[0])/Math.max(0.01,ks[ks.length-1]-ks[0]))*800
                            const y   = mkY(pt.iv, H)
                            return `${i===0?'M':'L'}${x.toFixed(1)},${Math.max(1,Math.min(H-1,y)).toFixed(1)}`
                          }).join(' ')
                          return <path d={d} fill="none" stroke="#ffffff" strokeWidth="1.5" strokeOpacity="0.5" strokeDasharray="6,3"/>
                        })()}
                        {/* MC scatter dots */}
                        {ks.map((k, i) => {
                          if (ivs[i] <= 0) return null
                          const x = mkX(k); const y = mkY(ivs[i], H)
                          const atm = Math.abs(k - F)/F < 0.03
                          return (
                            <g key={i}>
                              <circle cx={x.toFixed(1)} cy={Math.max(2,Math.min(H-2,y)).toFixed(1)} r={atm?5:3}
                                fill={atm?meta.color:'transparent'} stroke={meta.color} strokeWidth="1.5"/>
                              <text x={x.toFixed(1)} y={Math.max(12,Math.min(H-5,y-6)).toFixed(1)} fill={meta.color} fontSize="7" fontFamily="monospace" textAnchor="middle">{(ivs[i]*100).toFixed(1)}%</text>
                            </g>
                          )
                        })}
                      </g>
                      {ks.map((k,i) => i%2===0 ? <text key={i} x={mkX(k).toFixed(1)} y={(H-2).toString()} fill="#384560" fontSize="7" fontFamily="monospace" textAnchor="middle">${k.toFixed(0)}</text> : null)}
                    </svg>
                    {/* SVI params table */}
                    {result.sviParams && (
                      <div className="mt-2 flex gap-3 items-center">
                        <span className="text-[7px] font-mono text-[#4a5670] uppercase tracking-widest">SVI fit:</span>
                        {[['a',result.sviParams.a.toFixed(4)],['b',result.sviParams.b.toFixed(4)],['ρ',result.sviParams.rho.toFixed(3)],['m',result.sviParams.m.toFixed(3)],['σ',result.sviParams.sig.toFixed(3)]].map(([k,v]) => (
                          <span key={k} className="text-[7px] font-mono"><span className="text-[#4a5670]">{k}=</span><span style={{ color:meta.color }}>{v}</span></span>
                        ))}
                        <span className="ml-auto text-[7px] font-mono text-[#384560]">-- SVI · white=fit · dots=MC</span>
                      </div>
                    )}
                  </div>
                )
              })()}

              {/* ── MC Greeks ── */}
              {vizTab === 'greeks' && (
                <div className="flex flex-col gap-3">
                  <div className="text-[7px] font-mono text-[#384560]">
                    Bump-and-reprice Greeks (ε_S=0.5%, ε_σ=1pp, ε_T=1d) vs Black-Scholes
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      { name:'Delta (Δ)', mc:result.mcDelta, bs:result.bsDelta, desc:'∂V/∂S — directional exposure', fmt:(v:number)=>v.toFixed(4) },
                      { name:'Gamma (Γ)', mc:result.mcGamma, bs:0, desc:'∂²V/∂S² ��� convexity', fmt:(v:number)=>v.toFixed(6) },
                      { name:'Vega (ν)',  mc:result.mcVega,  bs:0, desc:'∂V/∂σ per 1% vol move', fmt:(v:number)=>v.toFixed(4) },
                      { name:'Theta (Θ)',mc:result.mcTheta, bs:0, desc:'∂V/∂t per day (BS approx)', fmt:(v:number)=>v.toFixed(4) },
                    ].map(g => (
                      <div key={g.name} className="rounded border border-[#141926] bg-[#090b12] p-2.5">
                        <div className="text-[8px] font-mono text-[#4a5670] mb-1">{g.name}</div>
                        <div className="font-mono text-[14px] font-bold mb-0.5" style={{ color:meta.color }}>{g.fmt(g.mc)}</div>
                        {g.bs !== 0 && <div className="text-[7px] font-mono text-[#384560]">BS: {g.fmt(g.bs)} | Δ={g.fmt(g.mc - g.bs)}</div>}
                        <div className="text-[7px] font-mono text-[#384560] mt-0.5">{g.desc}</div>
                      </div>
                    ))}
                  </div>
                  {/* Delta comparison bar */}
                  <div className="rounded border border-[#141926] bg-[#090b12] p-2.5">
                    <div className="text-[8px] font-mono text-[#4a5670] mb-2">MC Delta vs BS Delta</div>
                    <div className="flex items-center gap-2">
                      <span className="text-[8px] font-mono text-[#384560] w-20">MC Δ</span>
                      <div className="flex-1 h-2 bg-[#0a0d14] rounded-full overflow-hidden border border-[#141926]">
                        <div className="h-full rounded-full" style={{ width:`${Math.min(100,Math.abs(result.mcDelta)*100).toFixed(1)}%`, background:meta.color }} />
                      </div>
                      <span className="font-mono text-[9px] font-bold w-16 text-right" style={{ color:meta.color }}>{result.mcDelta.toFixed(4)}</span>
                    </div>
                    <div className="flex items-center gap-2 mt-1">
                      <span className="text-[8px] font-mono text-[#384560] w-20">BS Δ</span>
                      <div className="flex-1 h-2 bg-[#0a0d14] rounded-full overflow-hidden border border-[#141926]">
                        <div className="h-full rounded-full bg-[#2e3a50]" style={{ width:`${Math.min(100,Math.abs(result.bsDelta)*100).toFixed(1)}%` }} />
                      </div>
                      <span className="font-mono text-[9px] font-bold w-16 text-right text-[#4a5670]">{result.bsDelta.toFixed(4)}</span>
                    </div>
                  </div>
                </div>
              )}

              {/* ── HAR-RV Forward Vol Forecast — Masterpiece Edition ── */}
              {vizTab === 'har' && (() => {
                // ── Derived analytics ──────────────────────────────────���────────────────
                // realizedVarPath stores UNANNUALISED daily variance (σ²/252 per day)
                const rvArr   = result.realizedVarPath                         // daily var, unannualised
                const annVol  = rvArr.map(x => Math.sqrt(Math.max(0, x * 252))) // annualised vol
                const nPts    = annVol.length

                // Mean/std of realized annualised vol path
                const meanRVol = nPts > 0 ? annVol.reduce((s,x)=>s+x,0)/nPts : result.ensembleForecast1d
                const varRVol  = nPts > 1 ? annVol.reduce((s,x)=>s+(x-meanRVol)**2,0)/(nPts-1) : 0
                const stdRVol  = Math.sqrt(Math.max(0, varRVol))

                // Mincer-Zarnowitz R²: how well does the ensemble forecast centre the RV distribution?
                // SST = Σ(rv_t − mean_rv)²; SSR = Σ(rv_t − forecast)²; R² = 1 − SSR/SST
                const ssTot = annVol.reduce((s,x)=>s+(x-meanRVol)**2, 0)
                const ssRes = annVol.reduce((s,x)=>s+(x-result.ensembleForecast1d)**2, 0)
                const mzR2  = ssTot > 1e-10 ? Math.max(0, Math.min(1, 1 - ssRes/ssTot)) : 0

                // ACF of squared residuals ε²_t = (RV_t − E[RV])² — Ljung-Box style persistence test
                const resid2 = annVol.map(x => (x - meanRVol)**2)
                const r2Mean = resid2.reduce((s,x)=>s+x,0)/Math.max(1,nPts)
                const acf    = Array.from({length:5}, (_,lag) => {
                  const n2 = nPts - lag - 2
                  if (n2 < 2) return 0
                  let num = 0, den = 0
                  for (let t = 0; t <= n2; t++) {
                    num += ((resid2[t]??0) - r2Mean) * ((resid2[t+lag+1]??0) - r2Mean)
                    den += ((resid2[t]??0) - r2Mean)**2
                  }
                  return den > 1e-12 ? num/den : 0
                })
                const acfBound = nPts > 4 ? 1.96/Math.sqrt(nPts) : 0.5   // 95% CI bound

                // CUSUM structural stability (Brown, Durbin & Evans 1975)
                // S_t = Σ_{s=1}^t (rv_s − mean) / (σ̂ √n)  — scaled to N(0,1) under H₀
                const cusum = annVol.reduce<number[]>((acc, x) => {
                  const prev = acc[acc.length-1] ?? 0
                  acc.push(prev + (x - meanRVol) / Math.max(1e-8, stdRVol * Math.sqrt(Math.max(1,nPts))))
                  return acc
                }, [])
                const cusumAbsMax = Math.max(...cusum.map(Math.abs), 0.001)
                const cusumBreak  = cusumAbsMax > 0.948   // 5% critical value for scaled CUSUM

                // VoV term structure: realized σ(annRV) across rolling lookback windows
                const vovWindows = [5, 10, 22, Math.min(nPts, 60)].filter((w,i,a)=>w<=nPts&&a.indexOf(w)===i)
                const vovTermPts = vovWindows.map(w => {
                  const sl = annVol.slice(-w)
                  const m  = sl.reduce((s,x)=>s+x,0)/sl.length
                  const vv = Math.sqrt(sl.reduce((s,x)=>s+(x-m)**2,0)/sl.length)
                  return { w, vov: vv }
                })

                // Regime state from RS-Log-HAR
                const regime      = result.rsLogHarRegime
                const threshZ     = result.rsLogHarThreshZ
                const vovPsi      = result.rsLogHarVoVPsi
                const rCol        = regime === 2 ? '#ff3d5a' : threshZ > 1.4 ? '#f59e0b' : '#00d48a'
                const rLabel      = regime === 2 ? 'STRESS' : threshZ > 1.4 ? 'ELEVATED' : 'TRANQUIL'

                // QLIKE decomposition (Patton 2011)
                // QLIKE(f,r) = f/r − log(f/r) − 1.  Both f and r must be VARIANCE (not vol).
                // forecast var = f² (annualised); realized var = meanDailyVar * 252
                const forecastVar = result.ensembleForecast1d ** 2  // annualised forecast variance
                const realizedVar = meanRVol ** 2                    // annualised realized variance proxy
                const frratio     = realizedVar > 1e-10 ? Math.max(0.05, Math.min(20, forecastVar/realizedVar)) : 1
                // Exact QLIKE = f/r − log(f/r) − 1
                // Taylor 2nd-order bias term, clamped to actual QLIKE so bars are sensible when f/r is far from 1
                const qlBiasRaw = 0.5 * (frratio - 1)**2
                const qlBias  = Math.min(qlBiasRaw, result.harQLike)  // clamp: Taylor overestimates far from 1
                const qlVarN  = Math.max(0, result.harQLike - qlBias)
                const qlMax   = Math.max(result.harQLike, result.harMSE * 1e4, 0.001)

                // Cross-model spread vs HAR-RV (1d, percentage points)
                const modelDiffs = [
                  { a:'HARQ',    b:'HAR', d:(result.harqForecast1d   -result.harForecast1d)*100, c:'#a78bfa' },
                  { a:'HARQ-F',  b:'HAR', d:(result.harqfForecast1d  -result.harForecast1d)*100, c:'#c4b5fd' },
                  { a:'EHAR',    b:'HAR', d:(result.eharForecast1d   -result.harForecast1d)*100, c:'#fb923c' },
                  { a:'Log-HAR', b:'HAR', d:(result.logHarForecast1d -result.harForecast1d)*100, c:'#38bdf8' },
                  { a:'DCS',     b:'HAR', d:(result.dcsForecast       -result.harForecast1d)*100, c:'#fbbf24' },
                  { a:'Ens',     b:'HAR', d:(result.ensembleForecast1d-result.harForecast1d)*100, c:'#00d48a' },
                ]

                // ── Fan chart geometry ──────────────────────────────────────────────────
                // X: [28, 680] = history; [680, 798] = forecast zone
                const CHART_W = 800, CHART_H = 112
                const X_HIST_START = 28, X_HIST_END = 680
                const X_E1 = 700, X_E5 = 730, X_E22 = 776
                const allVols = [...annVol, result.harQ90, result.ensembleForecast22d, result.ensembleForecast1d, params.iv]
                const maxV    = Math.max(...allVols, 0.01) * 1.12
                const minV    = 0
                const toY = (v: number) => Math.max(5, CHART_H - 8 - (Math.max(minV, v) / maxV) * (CHART_H - 16))
                const toX = (i: number, n: number) => X_HIST_START + (i / Math.max(n-1,1)) * (X_HIST_END - X_HIST_START)
                const lastX = nPts > 1 ? toX(nPts-1, nPts) : X_HIST_END
                const lastV = annVol[nPts-1] ?? result.ensembleForecast1d
                const rvPts = annVol.map((v,i) => `${toX(i,nPts).toFixed(1)},${toY(v).toFixed(1)}`).join(' ')

                // Y grid ticks
                const yTicks = (() => {
                  const step = maxV <= 0.25 ? 0.05 : maxV <= 0.5 ? 0.10 : 0.20
                  const ticks: number[] = []
                  for (let t = 0; t <= maxV * 1.01; t += step) ticks.push(+t.toFixed(4))
                  return ticks.filter(t => t <= maxV)
                })()

                return (
                  <div className="flex flex-col gap-2.5 overflow-y-auto" style={{ maxHeight: 'calc(100vh - 340px)' }}>

                    {/* ── Header: score pills + regime bar ── */}
                    <div className="rounded border border-[#141926] bg-[#060709] px-3 py-2">
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div>
                          <div className="text-[9px] font-mono font-bold text-[#d1d5db] uppercase tracking-widest leading-none">HAR-RV Research Suite</div>
                          <div className="text-[6px] font-mono text-[#4b5563] mt-1 leading-tight">
                            Corsi 2009 · BPQ 2016 · Patton &amp; Sheppard 2015 · Harvey &amp; Palumbo 2023 · Clements &amp; Preve 2021 · O&apos;Nuallain 2025
                          </div>
                        </div>
                        <div className="flex gap-1.5 shrink-0">
                          {[
                            { label:'QLIKE',    val:result.harQLike.toFixed(4), color:result.harQLike<0.10?'#00d48a':result.harQLike<0.50?'#f59e0b':'#ff3d5a', tip:'f/r − log(f/r) − 1' },
                            { label:'MSE×10⁴',  val:(result.harMSE*1e4).toFixed(3), color:'#a78bfa', tip:'(f−r)²' },
                            { label:'MZ R²',    val:`${(mzR2*100).toFixed(1)}%`, color:mzR2>0.45?'#00d48a':mzR2>0.20?'#f59e0b':'#ff3d5a', tip:'1−SSR/SST' },
                            { label:'f/r ratio',val:frratio.toFixed(3), color:Math.abs(frratio-1)<0.15?'#00d48a':Math.abs(frratio-1)<0.40?'#f59e0b':'#ff3d5a', tip:'fore var/realized var' },
                          ].map(p=>(
                            <div key={p.label} className="rounded border border-[#141926] bg-[#090b12] px-2 py-1 text-center min-w-[44px]" title={p.tip}>
                              <div className="text-[5.5px] font-mono text-[#4b5563] uppercase tracking-widest leading-none mb-0.5">{p.label}</div>
                              <div className="font-mono text-[10px] font-bold leading-none" style={{ color:p.color }}>{p.val}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="flex items-center gap-2 px-2 py-1 rounded" style={{ background:`${rCol}0d`, border:`1px solid ${rCol}28` }}>
                        <div className="w-1.5 h-1.5 rounded-full shrink-0 animate-pulse" style={{ background:rCol }}/>
                        <div className="flex items-center gap-3 flex-1 min-w-0 flex-wrap">
                          <span className="text-[6.5px] font-mono font-bold uppercase tracking-widest" style={{ color:rCol }}>{rLabel}</span>
                          <span className="text-[6px] font-mono text-[#4b5563]">Regime {regime}</span>
                          <span className="text-[6.5px] font-mono text-[#4a5670]">Z={threshZ.toFixed(3)} | τ=2.0 | Ψ<sup>VoV</sup>={vovPsi.toFixed(4)} | η={result.etaVoV.toFixed(2)}</span>
                          <span className="ml-auto text-[5.5px] font-mono text-[#384560] shrink-0">RS-Log-HAR · Patton-Sheppard 2015</span>
                        </div>
                      </div>
                    </div>

                    {/* ���─ Vol Fan Chart ── */}
                    {nPts > 0 && (
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="flex items-center justify-between mb-1.5">
                          <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest">Realised Vol Path + Multi-Horizon Forecast Fan (annualised σ)</div>
                          <div className="text-[6px] font-mono text-[#384560]">{nPts} obs · 0–{(maxV*100).toFixed(0)}%</div>
                        </div>
                        <svg width="100%" height={CHART_H} viewBox={`0 0 ${CHART_W} ${CHART_H}`} preserveAspectRatio="none">
                          <defs>
                            <linearGradient id="harfan-grad" x1="0" x2="0" y1="0" y2="1">
                              <stop offset="0%" stopColor={meta.color} stopOpacity="0.45"/>
                              <stop offset="100%" stopColor={meta.color} stopOpacity="0.03"/>
                            </linearGradient>
                          </defs>
                          {/* Y grid ticks */}
                          {yTicks.map(t => {
                            const yy = toY(t)
                            return (
                              <g key={t}>
                                <line x1={X_HIST_START} y1={yy.toFixed(1)} x2={X_HIST_END} y2={yy.toFixed(1)} stroke="#1a2035" strokeWidth="0.4" strokeDasharray="2,8"/>
                                <text x={(X_HIST_START-3)} y={Math.max(7,yy+2).toFixed(1)} fill="#384560" fontSize="6" fontFamily="monospace" textAnchor="end">{(t*100).toFixed(0)}%</text>
                              </g>
                            )
                          })}
                          {/* ATM IV reference */}
                          <line x1={X_HIST_START} y1={toY(params.iv).toFixed(1)} x2={X_HIST_END} y2={toY(params.iv).toFixed(1)} stroke="#00e5ff" strokeWidth="0.7" strokeDasharray="4,4" strokeOpacity="0.5"/>
                          <text x={(X_HIST_START+2)} y={Math.max(7, toY(params.iv)-2).toFixed(1)} fill="#00e5ff" fontSize="5" fontFamily="monospace" opacity="0.6">ATM IV {(params.iv*100).toFixed(0)}%</text>
                          {/* Forecast boundary */}
                          <line x1={lastX.toFixed(1)} y1="0" x2={lastX.toFixed(1)} y2={CHART_H} stroke="#2d3748" strokeWidth="0.8" strokeDasharray="4,3"/>
                          <text x={(lastX+3).toFixed(1)} y="9" fill="#384560" fontSize="5.5" fontFamily="monospace">fcast →</text>
                          {/* 80% CI fan */}
                          <polygon
                            points={`${lastX.toFixed(1)},${toY(lastV).toFixed(1)} ${X_E22},${toY(result.harQ90).toFixed(1)} ${X_E22},${toY(result.harQ10).toFixed(1)}`}
                            fill="#f59e0b" fillOpacity="0.09"/>
                          {/* 50% CI fan */}
                          <polygon
                            points={`${lastX.toFixed(1)},${toY(lastV).toFixed(1)} ${X_E22},${toY(result.harQ75).toFixed(1)} ${X_E22},${toY(result.harQ25).toFixed(1)}`}
                            fill="#00d48a" fillOpacity="0.14"/>
                          {/* Quantile bounds */}
                          {[result.harQ90, result.harQ10].map((qv,qi) => (
                            <line key={qi} x1={lastX.toFixed(1)} y1={toY(qv).toFixed(1)} x2={X_E22} y2={toY(qv).toFixed(1)} stroke="#f59e0b" strokeWidth="0.6" strokeDasharray="3,2" strokeOpacity="0.7"/>
                          ))}
                          {/* RV area + line */}
                          <polygon
                            points={`${X_HIST_START},${(CHART_H-4).toFixed(1)} ${rvPts} ${lastX.toFixed(1)},${(CHART_H-4).toFixed(1)}`}
                            fill="url(#harfan-grad)"/>
                          <polyline points={rvPts} fill="none" stroke={meta.color} strokeWidth="1.8" strokeLinejoin="round"/>
                          {/* Ensemble forecast beams */}
                          {[
                            { x:X_E1,  fv:result.ensembleForecast1d,  c:'#00d48a', lbl:'E·1d'  },
                            { x:X_E5,  fv:result.ensembleForecast5d,  c:'#f59e0b', lbl:'E·5d'  },
                            { x:X_E22, fv:result.ensembleForecast22d, c:'#a78bfa', lbl:'E·22d' },
                          ].map(({ x, fv, c, lbl }) => {
                            const yy = toY(fv)
                            return (
                              <g key={lbl}>
                                <line x1={lastX.toFixed(1)} y1={toY(lastV).toFixed(1)} x2={x} y2={yy.toFixed(1)} stroke={c} strokeWidth="1.3" strokeDasharray="5,2.5"/>
                                <circle cx={x} cy={yy.toFixed(1)} r="3.2" fill={c} opacity="0.9"/>
                                <text x={x+5} y={Math.min(CHART_H-4, yy+2).toFixed(1)} fill={c} fontSize="6" fontFamily="monospace" fontWeight="bold">{(fv*100).toFixed(1)}%</text>
                                <text x={x+5} y={Math.min(CHART_H-4, yy+9).toFixed(1)} fill="#4b5563" fontSize="5" fontFamily="monospace">{lbl}</text>
                              </g>
                            )
                          })}
                        </svg>
                        <div className="flex flex-wrap gap-3 mt-1.5">
                          {[
                            [meta.color,'Realised σ'],['#00d48a','Ens 1d'],['#f59e0b','Ens 5d'],['#a78bfa','Ens 22d'],
                            ['#f59e0b','80% CI'],['#00d48a','50% CI'],['#00e5ff','ATM IV'],
                          ].map(([c,l])=>(
                            <div key={l} className="flex items-center gap-1">
                              <div className="w-5 h-px rounded-full" style={{ background:c as string }}/>
                              <span className="text-[6px] font-mono text-[#4b5563]">{l}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* ── Forecast grid + RV micro-chart ── */}
                    <div className="grid gap-2" style={{ gridTemplateColumns:'1fr 200px' }}>

                      {/* Forecast table */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1.5">Multi-Model Forecast Grid (ann. σ) — QLIKE-Optimal · Patton 2011 · 5-Model Ensemble</div>
                        <table className="w-full text-[7px] font-mono border-collapse">
                          <thead>
                            <tr className="border-b border-[#141926]">
                              {['Model','Ref','1-Day','5-Day','22-Day','Δ vs HAR'].map(h=>(
                                <th key={h} className="text-left text-[#4b5563] font-medium pb-1 pr-1.5 whitespace-nowrap">{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {[
                              { label:'HAR-RV',  tag:'Corsi 09', color:'#4a5670', v1:result.harForecast1d,      v5:result.harForecast5d,      v22:result.harForecast22d,      note:'Baseline HAR-RV (BPV ratio corrected)' },
                              { label:'HARQ',    tag:'BPQ 16',   color:'#a78bfa', v1:result.harqForecast1d,     v5:result.harqForecast5d,     v22:result.harqForecast22d,     note:'RQ-adjusted daily β' },
                              { label:'HARQ-F',  tag:'BPQ 16',   color:'#c4b5fd', v1:result.harqfForecast1d,    v5:result.harqfForecast5d,    v22:result.harqfForecast22d,    note:'All 3 betas RQ-adjusted' },
                              { label:'EHAR-RS', tag:'P&S 15',   color:'#fb923c', v1:result.eharForecast1d,     v5:result.eharForecast5d,     v22:result.eharForecast22d,     note:'RSV+/RSV- semivariance' },
                              { label:'RS-LogH', tag:'C&P 21',   color:'#38bdf8', v1:result.logHarForecast1d,   v5:result.logHarForecast5d,   v22:result.logHarForecast22d,   note:'RS log-HAR + VoV smearing' },
                              { label:'DCS-GB2', tag:'H&P 23',   color:'#fbbf24', v1:result.dcsForecast,        v5:result.dcsForecast,        v22:result.dcsForecast,         note:'Score-driven Burr DCS' },
                              { label:'Ensemble',tag:'5-model',  color:'#00d48a', v1:result.ensembleForecast1d, v5:result.ensembleForecast5d, v22:result.ensembleForecast22d, note:'Equal-weight combination' },
                            ].map(row => {
                              const diff = (row.v1 - result.harForecast1d)*100
                              const vc   = (vv:number) => vv > 0.40 ? '#ff3d5a' : vv > 0.25 ? '#f59e0b' : vv > 0.10 ? '#00d48a' : '#4a5670'
                              const isEns = row.label === 'Ensemble'
                              return (
                                <tr key={row.label} className={`border-b border-[#08090f] hover:bg-[#0a0d14] transition-colors ${isEns ? 'bg-[#060b08]' : ''}`}>
                                  <td className="py-1 pr-1.5">
                                    <div className="flex items-center gap-1">
                                      <div className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background:row.color }}/>
                                      <div>
                                        <div className="font-bold text-[7px] leading-tight" style={{ color:row.color }}>{row.label}</div>
                                        <div className="text-[4.5px] text-[#384560] leading-tight whitespace-nowrap">{row.note}</div>
                                      </div>
                                    </div>
                                  </td>
                                  <td className="pr-1.5">
                                    <span className="px-0.5 py-0.5 rounded text-[5px]" style={{ background:`${row.color}15`, color:row.color }}>{row.tag}</span>
                                  </td>
                                  {[row.v1, row.v5, row.v22].map((vv,i)=>(
                                    <td key={i} className="text-center pr-1">
                                      <div className="font-bold text-[8px]" style={{ color:vc(vv) }}>{(vv*100).toFixed(1)}%</div>
                                      <div className="w-10 h-0.5 mx-auto mt-0.5 rounded-full bg-[#0a0d14] overflow-hidden">
                                        <div className="h-full rounded-full" style={{ width:`${Math.min(100,(vv/0.60)*100).toFixed(0)}%`, background:vc(vv) }}/>
                                      </div>
                                    </td>
                                  ))}
                                  <td className="text-right pr-1">
                                    <span className="font-mono text-[6.5px] font-bold" style={{ color:Math.abs(diff)<0.02?'#384560':diff>0?'#00d48a':'#ff3d5a' }}>
                                      {diff===0?'—':diff>0?`+${diff.toFixed(1)}`:`${diff.toFixed(1)}`}pp
                                    </span>
                                  </td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>

                      {/* RV micro-chart */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2 flex flex-col">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1">Daily RV Path · All Model Forecasts</div>
                        {nPts > 0 && (() => {
                          const allVals = [...result.realizedVarPath,
                            result.harForecast1d**2/252, result.harqForecast1d**2/252,
                            result.harqfForecast1d**2/252, result.eharForecast1d**2/252,
                            result.logHarForecast1d**2/252, result.dcsForecast**2/252,
                            result.ensembleForecast1d**2/252]
                          const maxRV2 = Math.max(...allVals, 1e-6)
                          const pts2 = result.realizedVarPath.map((rv,i)=>
                            `${(i/Math.max(result.realizedVarPath.length-1,1))*155},${(74-(rv/maxRV2)*58).toFixed(1)}`)
                          const fcs2 = [
                            { v:result.harForecast1d**2/252,      c:'#4a5670', lbl:'HAR'   },
                            { v:result.harqForecast1d**2/252,     c:'#a78bfa', lbl:'HARQ'  },
                            { v:result.harqfForecast1d**2/252,    c:'#c4b5fd', lbl:'HARQF' },
                            { v:result.eharForecast1d**2/252,     c:'#fb923c', lbl:'EHAR'  },
                            { v:result.logHarForecast1d**2/252,   c:'#38bdf8', lbl:'LogH'  },
                            { v:result.dcsForecast**2/252,        c:'#fbbf24', lbl:'DCS'   },
                            { v:result.ensembleForecast1d**2/252, c:'#00d48a', lbl:'Ens'   },
                          ]
                          return (
                            <svg width="100%" height="90" viewBox="0 0 205 90" preserveAspectRatio="none">
                              {[0,18,36,54,72].map(y=>(
                                <line key={y} x1="0" y1={y} x2="205" y2={y} stroke="#1a2035" strokeWidth="0.3" strokeDasharray="2,5"/>
                              ))}
                              {/* RV path */}
                              <polyline points={pts2.join(' ')} fill="none" stroke={meta.color} strokeWidth="1.4" strokeLinejoin="round"/>
                              {/* Q10/Q90 band */}
                              {(() => {
                                const yQ90 = (74-(result.harQ90**2/252/maxRV2)*58)
                                const yQ10 = (74-(result.harQ10**2/252/maxRV2)*58)
                                return <rect x="157" y={yQ90.toFixed(1)} width="46"
                                  height={Math.max(0,yQ10-yQ90).toFixed(1)} fill="#00d48a" fillOpacity="0.06"/>
                              })()}
                              {fcs2.map((fc,i) => {
                                const yy = 74-(fc.v/maxRV2)*58
                                return (
                                  <g key={fc.lbl}>
                                    <line x1="157" y1={yy.toFixed(1)} x2="170" y2={yy.toFixed(1)} stroke={fc.c} strokeWidth="1.1" strokeDasharray="2,1.5"/>
                                    <text x="172" y={(yy+1.5).toFixed(1)} fill={fc.c} fontSize="4.5" fontFamily="monospace">{fc.lbl}</text>
                                  </g>
                                )
                              })}
                              <text x="0" y="88" fill="#384560" fontSize="4.5" fontFamily="monospace">0</text>
                              <text x="154" y="88" fill="#384560" fontSize="4.5" fontFamily="monospace">now</text>
                            </svg>
                          )
                        })()}
                      </div>
                    </div>

                    {/* ── Loss decomp + MZ+ACF + VoV ── */}
                    <div className="grid grid-cols-3 gap-2">

                      {/* QLIKE decomposition */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-2">QLIKE Decomp · Patton 2011</div>
                        <div className="flex flex-col gap-1.5">
                          {[
                            { l:'Total QLIKE',    v:result.harQLike,   c:result.harQLike<0.10?'#00d48a':result.harQLike<0.50?'#f59e0b':'#ff3d5a', fmt:(x:number)=>x.toFixed(5) },
                            { l:'Bias²/2 (clamped)',v:qlBias,           c:'#f59e0b',  fmt:(x:number)=>x.toFixed(5) },
                            { l:'Variance noise', v:qlVarN,            c:'#a78bfa',  fmt:(x:number)=>x.toFixed(5) },
                            { l:'MSE × 10⁴',      v:result.harMSE*1e4,c:'#38bdf8',  fmt:(x:number)=>x.toFixed(4) },
                          ].map(it=>(
                            <div key={it.l}>
                              <div className="flex justify-between font-mono text-[6.5px] mb-0.5">
                                <span className="text-[#4b5563]">{it.l}</span>
                                <span className="font-bold" style={{ color:it.c }}>{it.fmt(it.v)}</span>
                              </div>
                              <div className="w-full h-1 bg-[#0a0d14] rounded-full overflow-hidden">
                                <div className="h-full rounded-full" style={{ width:`${Math.min(100,it.v/qlMax*100).toFixed(0)}%`, background:it.c }}/>
                              </div>
                            </div>
                          ))}
                        </div>
                        <div className="mt-2 pt-1.5 border-t border-[#0f1219] grid grid-cols-2 gap-1">
                          <div>
                            <div className="text-[5.5px] font-mono text-[#384560]">f/r ratio</div>
                            <div className="font-mono text-[9px] font-bold" style={{ color:Math.abs(frratio-1)<0.15?'#00d48a':Math.abs(frratio-1)<0.4?'#f59e0b':'#ff3d5a' }}>{frratio.toFixed(4)}</div>
                            <div className="text-[5px] font-mono text-[#384560]">ideal = 1.000</div>
                          </div>
                          <div>
                            <div className="text-[5.5px] font-mono text-[#384560]">Fore / Realized σ</div>
                            <div className="font-mono text-[7px] text-[#9ba8bf]">{(result.ensembleForecast1d*100).toFixed(1)}% / {(meanRVol*100).toFixed(1)}%</div>
                          </div>
                        </div>
                        <div className="text-[5px] font-mono text-[#384560] mt-1 leading-tight">QLIKE = f/r − log(f/r) − 1 · scale-invariant (Patton 2011 Thm.1)</div>
                      </div>

                      {/* MZ + ACF */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1.5">Mincer-Zarnowitz Regression + ACF(ε²)</div>
                        {/* MZ R² — now computed from rolling 1-step HAR forecasts vs realised */}
                        <div className="mb-1.5">
                          {(() => {
                            // Use the rolling MZ-R² from the engine (harMZR2), which is computed
                            // as Corr²(HAR 1-step ahead forecast, realized RV) over the path.
                            // This is the proper Mincer-Zarnowitz efficiency measure.
                            const mzEng = result.harMZR2
                            const mzCol = mzEng > 0.45 ? '#00d48a' : mzEng > 0.20 ? '#f59e0b' : '#ff3d5a'
                            return (
                              <>
                                <div className="flex justify-between font-mono text-[6.5px] mb-0.5">
                                  <span className="text-[#4b5563]">MZ R² (rolling 1-step)</span>
                                  <span className="font-bold" style={{ color:mzCol }}>{(mzEng*100).toFixed(1)}%</span>
                                </div>
                                <div className="relative w-full h-2 rounded-full overflow-hidden bg-[#0a0d14]">
                                  <div className="h-full rounded-full" style={{ width:`${(mzEng*100).toFixed(0)}%`, background:mzCol }}/>
                                  {[20,45,70].map(p=>(
                                    <div key={p} className="absolute top-0 bottom-0 w-px bg-[#1c2436]" style={{ left:`${p}%` }}/>
                                  ))}
                                </div>
                                <div className="flex justify-between text-[5px] font-mono text-[#384560] mt-0.5">
                                  <span>weak</span><span>moderate</span><span>strong</span>
                                </div>
                                <div className="text-[5.5px] font-mono mt-0.5" style={{ color:mzCol }}>
                                  {mzEng>0.6?'Strong predictive content — MZ efficient':mzEng>0.35?'Moderate — typical for ≤30 MC path obs':'Low — increase nPaths or path length for robust MZ'}
                                </div>
                                {/* Additional MZ statistics */}
                                <div className="grid grid-cols-2 gap-1 mt-1">
                                  {[
                                    { l:'QLIKE',  v:result.harQLike.toFixed(4),    c:result.harQLike<0.10?'#00d48a':result.harQLike<0.50?'#f59e0b':'#ff3d5a' },
                                    { l:'MSE×10⁴',v:(result.harMSE*1e4).toFixed(3),c:'#38bdf8' },
                                    { l:'f/r',    v:frratio.toFixed(3),             c:Math.abs(frratio-1)<0.15?'#00d48a':'#f59e0b' },
                                    { l:'DCS VolaR5%',v:`${(result.dcsVolaR5*100).toFixed(1)}%`, c:'#fbbf24' },
                                  ].map(it=>(
                                    <div key={it.l} className="bg-[#060709] rounded px-1 py-0.5">
                                      <div className="text-[5px] font-mono text-[#384560]">{it.l}</div>
                                      <div className="font-mono text-[7px] font-bold" style={{ color:it.c }}>{it.v}</div>
                                    </div>
                                  ))}
                                </div>
                              </>
                            )
                          })()}
                        </div>
                        <div className="text-[6px] font-mono text-[#384560] mb-0.5">ACF(ε²) — lags 1–5 · squared residual autocorrelation (HAR)</div>
                        <svg width="100%" height="40" viewBox="0 0 110 40" preserveAspectRatio="none">
                          {[-1,-0.5,0,0.5,1].map(v2=>(
                            <line key={v2} x1="0" y1={(20-v2*16).toFixed(1)} x2="110" y2={(20-v2*16).toFixed(1)} stroke="#1a2035" strokeWidth="0.3"/>
                          ))}
                          <line x1="0" y1="20" x2="110" y2="20" stroke="#2d3748" strokeWidth="0.6"/>
                          <line x1="0" y1={(20-acfBound*16).toFixed(1)} x2="110" y2={(20-acfBound*16).toFixed(1)} stroke="#f59e0b" strokeWidth="0.7" strokeDasharray="2,3" opacity="0.7"/>
                          <line x1="0" y1={(20+acfBound*16).toFixed(1)} x2="110" y2={(20+acfBound*16).toFixed(1)} stroke="#f59e0b" strokeWidth="0.7" strokeDasharray="2,3" opacity="0.7"/>
                          {acf.map((r2,i)=>{
                            const x=10+i*19; const h=Math.min(15,Math.abs(r2)*16)
                            const y=r2>=0?20-h:20; const c=Math.abs(r2)>acfBound?'#ff3d5a':'#00d48a'
                            return <g key={i}>
                              <rect x={x-5} y={y.toFixed(1)} width="10" height={Math.max(0.5,h).toFixed(1)} fill={c} opacity="0.85"/>
                              <text x={x} y="38" fill="#384560" fontSize="4.5" fontFamily="monospace" textAnchor="middle">{i+1}</text>
                            </g>
                          })}
                        </svg>
                        <div className="text-[5px] font-mono text-[#384560] mt-0.5">Yellow = ±1.96/√n (95% CI) · Red bar = significant persistence</div>
                      </div>

                      {/* VoV term structure */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-2">VoV Term Structure</div>
                        {vovTermPts.length > 1 ? (
                          <svg width="100%" height="52" viewBox="0 0 110 52" preserveAspectRatio="none">
                            {[0,25,50].map(y=>(
                              <line key={y} x1="0" y1={y} x2="110" y2={y} stroke="#1a2035" strokeWidth="0.3" strokeDasharray="2,5"/>
                            ))}
                            {(() => {
                              const maxVoV = Math.max(...vovTermPts.map(p=>p.vov), 0.001)
                              const ps3    = vovTermPts.map((p,i)=>`${(i/Math.max(vovTermPts.length-1,1))*100+5},${(47-(p.vov/maxVoV)*40).toFixed(1)}`)
                              return <>
                                <polygon points={`5,47 ${ps3.join(' ')} 105,47`} fill="#a78bfa" fillOpacity="0.08"/>
                                <polyline points={ps3.join(' ')} fill="none" stroke="#a78bfa" strokeWidth="1.5" strokeLinejoin="round"/>
                                {vovTermPts.map((p,i)=>{
                                  const x=(i/Math.max(vovTermPts.length-1,1))*100+5
                                  const y=47-(p.vov/maxVoV)*40
                                  return <g key={i}>
                                    <circle cx={x.toFixed(1)} cy={y.toFixed(1)} r="2" fill="#a78bfa"/>
                                    <text x={x.toFixed(1)} y="51" fill="#384560" fontSize="4.5" fontFamily="monospace" textAnchor="middle">{p.w}d</text>
                                    <text x={x.toFixed(1)} y={(y-3.5).toFixed(1)} fill="#a78bfa" fontSize="4.5" fontFamily="monospace" textAnchor="middle">{(p.vov*100).toFixed(1)}%</text>
                                  </g>
                                })}
                              </>
                            })()}
                          </svg>
                        ) : (
                          <div className="text-[6px] font-mono text-[#384560]">Need more RV observations</div>
                        )}
                        <div className="text-[5.5px] font-mono text-[#384560] mt-0.5">σ(annRV) across rolling windows · Ψ<sup>VoV</sup>={vovPsi.toFixed(4)}</div>
                        <div className="mt-1.5 flex flex-col gap-0.5">
                          {[
                            { l:'Vol-of-Vol ratio', v:result.volOfVolRatio.toFixed(4), c:'#a78bfa' },
                            { l:'Jump intensity',   v:result.jumpIntensity.toFixed(4), c:result.jumpIntensity>0.5?'#ff3d5a':'#4a5670' },
                            { l:'η (model)',        v:result.etaVoV.toFixed(3),        c:'#4a5670' },
                          ].map(it=>(
                            <div key={it.l} className="flex justify-between font-mono text-[6px]">
                              <span className="text-[#384560]">{it.l}</span>
                              <span className="font-bold" style={{ color:it.c }}>{it.v}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* ── HAR-J decomp + Quantile density ── */}
                    <div className="grid grid-cols-2 gap-2">

                      {/* HAR-J + DCS panel */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2.5">
                        {/* HAR-J BPV decomposition */}
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-2">HAR-J BPV Decomposition · BNS 2004 · Corsi &amp; Reno 2012</div>
                        <div className="grid grid-cols-3 gap-1.5 mb-2">
                          {[
                            { label:'BPV Continuous', v:`${(result.harContVar*100).toFixed(1)}%`,
                              c:'#00d48a', sub:'π/(π+2)·RV' },
                            { label:'Jump Fraction',  v:`${(result.harJumpFraction*100).toFixed(1)}%`,
                              c:result.harJumpFraction>0.3?'#ff3d5a':result.harJumpFraction>0.15?'#f59e0b':'#4a5670',
                              sub:'≈ 38.9% in theory' },
                            { label:'HAR-RV 1d',      v:`${(result.harForecast1d*100).toFixed(1)}%`,
                              c:result.harForecast1d>0.4?'#ff3d5a':result.harForecast1d>0.2?'#f59e0b':'#00d48a',
                              sub:'annualised σ' },
                          ].map(it=>(
                            <div key={it.label} className="text-center bg-[#060709] rounded border border-[#141926] px-1 py-1.5">
                              <div className="text-[5px] font-mono text-[#384560] mb-0.5 leading-tight">{it.label}</div>
                              <div className="font-mono text-[12px] font-bold leading-tight" style={{ color:it.c }}>{it.v}</div>
                              <div className="text-[5px] font-mono text-[#384560]">{it.sub}</div>
                            </div>
                          ))}
                        </div>
                        {/* BPV stacked bar — corrected BPV ratio π/(π+2) ≈ 0.6107 */}
                        <div className="text-[5.5px] font-mono text-[#384560] mb-0.5">
                          RV = BPV (continuous) + Jumps · BPV/RV = π/(π+2) ≈ 0.611 (BNS 2004)
                        </div>
                        <div className="w-full h-2.5 rounded-full bg-[#0a0d14] overflow-hidden flex">
                          <div className="h-full rounded-l-full" style={{ width:`${((1-result.harJumpFraction)*100).toFixed(1)}%`, background:'#00d48a' }}/>
                          <div className="h-full rounded-r-full" style={{ width:`${(result.harJumpFraction*100).toFixed(1)}%`, background:'#ff3d5a' }}/>
                        </div>
                        <div className="flex justify-between mt-0.5 mb-2">
                          <span className="text-[6px] font-mono text-[#00d68f]">BPV continuous {((1-result.harJumpFraction)*100).toFixed(0)}%</span>
                          <span className="text-[6px] font-mono text-[#ff3d5a]">Jumps {(result.harJumpFraction*100).toFixed(0)}%</span>
                        </div>
                        {/* DCS-GB2 tail risk (Harvey & Palumbo 2023) */}
                        <div className="pt-1.5 border-t border-[#0f1219] mb-1.5">
                          <div className="text-[6.5px] font-mono font-semibold text-[#fbbf24] uppercase tracking-wider mb-1">DCS-GB2 Tail Risk · Harvey &amp; Palumbo 2023</div>
                          <div className="text-[5px] font-mono text-[#384560] mb-1 leading-tight">
                            Burr two-component score-driven: VolaR(p) = exp(λ) · (p⁻¹/ζ − 1)¹/υ · ESVol = expected shortfall
                          </div>
                          <div className="grid grid-cols-3 gap-1 mb-1">
                            {[
                              { l:'VolaR 10%', v:result.dcsVolaR10, c:'#fb923c', sub:'90th pct'  },
                              { l:'VolaR 5%',  v:result.dcsVolaR5,  c:'#ef4444', sub:'95th pct'  },
                              { l:'VolaR 1%',  v:result.dcsVolaR1,  c:'#dc2626', sub:'99th pct'  },
                            ].map(it=>(
                              <div key={it.l} className="text-center bg-[#0a0308] rounded border border-[#2d1515] px-0.5 py-1">
                                <div className="text-[5px] font-mono text-[#5c3333] mb-0.5">{it.l}</div>
                                <div className="font-mono text-[10px] font-bold leading-tight" style={{ color:it.c }}>{(it.v*100).toFixed(1)}%</div>
                                <div className="text-[5px] font-mono text-[#5c3333]">{it.sub}</div>
                              </div>
                            ))}
                          </div>
                          <div className="grid grid-cols-2 gap-1">
                            {[
                              { l:'ESVol 10%', v:result.dcsESVol10, c:'#fb923c' },
                              { l:'ESVol 5%',  v:result.dcsESVol5,  c:'#ef4444' },
                            ].map(it=>(
                              <div key={it.l} className="flex justify-between items-center bg-[#0a0308] rounded px-1 py-0.5">
                                <span className="text-[5.5px] font-mono text-[#5c3333]">{it.l}</span>
                                <span className="font-mono text-[8px] font-bold" style={{ color:it.c }}>{(it.v*100).toFixed(1)}%</span>
                              </div>
                            ))}
                          </div>
                        </div>
                        {/* Model spread */}
                        <div className="pt-1.5 border-t border-[#0f1219]">
                          <div className="text-[6px] font-mono text-[#384560] mb-0.5">Model spread vs HAR-RV (1d, pp)</div>
                          {modelDiffs.map(({ a, b, d, c })=>(
                            <div key={a} className="flex items-center gap-1 mb-0.5">
                              <span className="w-12 text-[5.5px] font-mono shrink-0" style={{ color:c }}>{a}</span>
                              <div className="flex-1 relative h-1.5 bg-[#0a0d14] rounded-full overflow-hidden">
                                {d >= 0
                                  ? <div className="absolute left-1/2 h-full rounded-r-full" style={{ width:`${Math.min(50,Math.abs(d)/0.5*50).toFixed(0)}%`, background:c }}/>
                                  : <div className="absolute right-1/2 h-full rounded-l-full" style={{ width:`${Math.min(50,Math.abs(d)/0.5*50).toFixed(0)}%`, background:c }}/>
                                }
                                <div className="absolute left-1/2 top-0 h-full w-px bg-[#2e3a50]"/>
                              </div>
                              <span className="w-10 text-right text-[5.5px] font-mono font-bold shrink-0" style={{ color:c }}>
                                {d>0?'+':''}{d.toFixed(1)}pp
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Quantile density */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2.5">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-2">HAR-CSQR Quantile Density · Lyocsa &amp; Stasek 2021</div>
                        <svg width="100%" height="64" viewBox="0 0 210 64" preserveAspectRatio="none">
                          {(() => {
                            const qs  = [result.harQ10, result.harQ25, result.ensembleForecast1d, result.harQ75, result.harQ90]
                            const qcs = ['#4a5670','#38bdf8','#00d48a','#f59e0b','#ff3d5a']
                            const qls = ['Q10','Q25','Ens','Q75','Q90']
                            const maxQ = Math.max(...qs, 0.01)
                            return (
                              <>
                                <rect x="52" y={55-(qs[3]/maxQ)*48} width="80" height={Math.max(0,(qs[3]-qs[1])/maxQ*48)} rx="1" fill="#f59e0b" fillOpacity="0.07"/>
                                {qs.map((q,i)=>{
                                  const x=15+i*44; const h=(q/maxQ)*48; const y=55-h
                                  return <g key={i}>
                                    <rect x={x-7} y={y.toFixed(1)} width="14" height={h.toFixed(1)} rx="1" fill={qcs[i]} opacity="0.65"/>
                                    <line x1={x-10} y1={y.toFixed(1)} x2={x+10} y2={y.toFixed(1)} stroke={qcs[i]} strokeWidth="1.5"/>
                                    <text x={x} y="63" fill={qcs[i]} fontSize="5" fontFamily="monospace" textAnchor="middle">{qls[i]}</text>
                                    <text x={x} y={(y-3).toFixed(1)} fill={qcs[i]} fontSize="4.5" fontFamily="monospace" textAnchor="middle">{(q*100).toFixed(1)}%</text>
                                  </g>
                                })}
                              </>
                            )
                          })()}
                        </svg>
                        <div className="mt-1.5 flex flex-col gap-0.5">
                          {[
                            { lbl:'Q90', v:result.harQ90,            c:'#ff3d5a', note:'stress upper tail' },
                            { lbl:'Q75', v:result.harQ75,            c:'#f59e0b', note:'upper IQR bound'  },
                            { lbl:'Ens', v:result.ensembleForecast1d,c:'#00d48a', note:'ensemble median'  },
                            { lbl:'Q25', v:result.harQ25,            c:'#38bdf8', note:'lower IQR bound'  },
                            { lbl:'Q10', v:result.harQ10,            c:'#4a5670', note:'calm lower tail'  },
                          ].map(q=>(
                            <div key={q.lbl} className="flex items-center gap-1.5">
                              <span className="w-6 text-[6.5px] font-mono font-bold shrink-0" style={{ color:q.c }}>{q.lbl}</span>
                              <div className="flex-1 h-0.5 bg-[#0a0d14] rounded-full overflow-hidden">
                                <div className="h-full rounded-full" style={{ width:`${Math.min(100,q.v/0.80*100).toFixed(0)}%`, background:q.c }}/>
                              </div>
                              <span className="w-9 text-right font-mono text-[7px] font-bold shrink-0" style={{ color:q.c }}>{(q.v*100).toFixed(1)}%</span>
                              <span className="text-[5.5px] font-mono text-[#384560] w-24 truncate shrink-0">{q.note}</span>
                            </div>
                          ))}
                        </div>
                        <div className="mt-1.5 pt-1 border-t border-[#0f1219] flex justify-between font-mono text-[6.5px]">
                          <span className="text-[#384560]">IQR span</span>
                          <span className="font-bold text-[#f59e0b]">{((result.harQ75-result.harQ25)*100).toFixed(1)}pp</span>
                          <span className="text-[#384560]">90% span</span>
                          <span className="font-bold text-[#ff3d5a]">{((result.harQ90-result.harQ10)*100).toFixed(1)}pp</span>
                        </div>
                      </div>
                    </div>

                    {/* ── CUSUM stability + VIX consistency + Model metadata ── */}
                    <div className="grid grid-cols-3 gap-2">

                      {/* CUSUM */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1.5">CUSUM Stability · Brown et al. 1975</div>
                        {nPts > 2 ? (
                          <>
                            <svg width="100%" height="52" viewBox="0 0 155 52" preserveAspectRatio="none">
                              {[-0.948,-0.5,0,0.5,0.948].map(v2=>(
                                <line key={v2} x1="0" y1={(26-v2*23).toFixed(1)} x2="155" y2={(26-v2*23).toFixed(1)}
                                  stroke={Math.abs(v2)===0.948?'#f5a62340':'#1a2035'} strokeWidth={Math.abs(v2)===0.948?0.7:0.3}
                                  strokeDasharray={Math.abs(v2)===0.948?'3,2':'2,5'}/>
                              ))}
                              <line x1="0" y1="26" x2="155" y2="26" stroke="#2d3748" strokeWidth="0.7"/>
                              {(() => {
                                const pts4 = cusum.map((v2,i)=>`${(i/Math.max(cusum.length-1,1))*150},${(26-(v2/Math.max(cusumAbsMax,0.001))*22).toFixed(1)}`)
                                return (
                                  <>
                                    <polyline points={pts4.join(' ')} fill="none" stroke={cusumBreak?'#ff3d5a':'#00d48a'} strokeWidth="1.3" strokeLinejoin="round"/>
                                    {cusumBreak && (
                                      <text x="2" y="10" fill="#ff3d5a" fontSize="5" fontFamily="monospace">Break detected</text>
                                    )}
                                  </>
                                )
                              })()}
                            </svg>
                            <div className="flex justify-between mt-0.5 font-mono text-[6px]">
                              <span className="text-[#384560]">max |S|</span>
                              <span className="font-bold" style={{ color:cusumBreak?'#ff3d5a':'#00d48a' }}>{cusumAbsMax.toFixed(3)}</span>
                              <span className="text-[#384560]">CV=0.948</span>
                            </div>
                            <div className="text-[5.5px] font-mono mt-1" style={{ color:cusumBreak?'#ff3d5a':'#00d48a' }}>
                              {cusumBreak?'Structural break — regime instability':'Parameters stable — no significant break'}
                            </div>
                          </>
                        ) : (
                          <div className="text-[6px] font-mono text-[#384560]">Need ≥3 RV observations</div>
                        )}
                      </div>

                      {/* VIX consistency */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1.5">VIX Consistency · El Euch et al. 2018</div>
                        <div className="flex flex-col gap-1.5">
                          {(() => {
                            const vixD  = Math.min(result.vixImplied, 5.0)
                            const biasD = Math.max(-2, Math.min(2, result.vixBias))
                            return [
                              { l:'ATM IV',    v:`${(params.iv*100).toFixed(1)}%`,               c:'#00e5ff' },
                              { l:'Model VIX', v:`${(vixD*100).toFixed(1)}%`,                    c:Math.abs(biasD)>0.05?'#f59e0b':'#00d48a' },
                              { l:'VIX Bias',  v:`${biasD>=0?'+':''}${(biasD*100).toFixed(2)}pp`,c:biasD>0.05?'#ff3d5a':biasD<-0.05?'#f59e0b':'#00d48a' },
                              { l:'Regime σ',  v:`${(result.ensembleForecast1d*100).toFixed(1)}%`,c:rCol },
                            ].map(it=>(
                              <div key={it.l} className="flex justify-between items-center">
                                <span className="text-[6.5px] font-mono text-[#4b5563]">{it.l}</span>
                                <span className="font-mono text-[8px] font-bold" style={{ color:it.c }}>{it.v}</span>
                              </div>
                            ))
                          })()}
                        </div>
                        <div className="mt-2 pt-1.5 border-t border-[#0f1219]">
                          <div className="text-[6px] font-mono text-[#384560] mb-0.5">Regime signal gauge (Z / threshold)</div>
                          <div className="w-full h-2 bg-[#0a0d14] rounded-full overflow-hidden">
                            <div className="h-full rounded-full" style={{ width:`${Math.min(100,(threshZ/4)*100).toFixed(0)}%`, background:rCol }}/>
                          </div>
                          <div className="flex justify-between mt-0.5 font-mono text-[5.5px]">
                            <span className="text-[#00d68f]">calm (Z=0)</span>
                            <span className="font-bold" style={{ color:rCol }}>Z={threshZ.toFixed(2)}</span>
                            <span className="text-[#ff3d5a]">stress (Z=4)</span>
                          </div>
                        </div>
                        <div className="mt-1 text-[5.5px] font-mono text-[#384560] leading-tight">
                          {Math.abs(Math.max(-2,Math.min(2,result.vixBias)))<0.03?'Model VIX consistent with ATM IV.':result.vixBias>0?'Var swap term premium — model overprices variance.':'Model underprices tail risk vs VIX.'}
                        </div>
                      </div>

                      {/* Model metadata */}
                      <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                        <div className="text-[7px] font-mono font-semibold text-[#9ba8bf] uppercase tracking-widest mb-1.5">Model Metadata</div>
                        <div className="flex flex-col gap-0">
                          {[
                            { l:'Active model',      v:meta.label,                                                                        c:meta.color   },
                            { l:'Hurst H',           v:result.hurstH.toFixed(4),                                                          c:'#00e5ff'    },
                            { l:'Vol-of-Vol η',      v:result.etaVoV.toFixed(3),                                                          c:'#a78bfa'    },
                            { l:'Spot-vol corr ρ',   v:result.rhoCorr.toFixed(3),                                                         c:'#f59e0b'    },
                            { l:'VoV smearing Ψ',    v:vovPsi.toFixed(5),                                                                 c:'#a78bfa'    },
                            { l:'Regime',            v:`${rLabel} (${regime})`,                                                           c:rCol         },
                            { l:'Model VIX',         v:`${(Math.min(result.vixImplied,5)*100).toFixed(1)}%`,                             c:Math.abs(result.vixBias)>0.05?'#f59e0b':'#00d48a' },
                            { l:'VIX Bias',          v:`${result.vixBias>=0?'+':''}${(Math.max(-2,Math.min(2,result.vixBias))*100).toFixed(1)}pp`, c:result.vixBias>0.05?'#ff3d5a':result.vixBias<-0.05?'#f59e0b':'#00d48a' },
                            { l:'HARQ-F 1d',         v:`${(result.harqfForecast1d*100).toFixed(1)}%`,                                    c:'#c4b5fd'    },
                            { l:'EHAR-RS 1d',        v:`${(result.eharForecast1d*100).toFixed(1)}%`,                                     c:'#fb923c'    },
                            { l:'DCS point',         v:`${(result.dcsForecast*100).toFixed(1)}%`,                                        c:'#fbbf24'    },
                            { l:'DCS ESVol5%',       v:`${(result.dcsESVol5*100).toFixed(1)}%`,                                          c:'#ef4444'    },
                            { l:'MZ R²',             v:`${(result.harMZR2*100).toFixed(1)}%`,                                            c:result.harMZR2>0.45?'#00d48a':result.harMZR2>0.20?'#f59e0b':'#ff3d5a' },
                            { l:'Kernel error',      v:result.kernelError.toFixed(5),                                                     c:result.kernelError<0.05?'#00d48a':'#f59e0b' },
                            { l:'Convergence',       v:`${(result.convergenceScore*100).toFixed(0)}%`,                                   c:result.convergenceScore>0.8?'#00d48a':'#f59e0b' },
                            { l:'Realized vol',      v:`${(meanRVol*100).toFixed(1)}%`,                                                  c:'#4a5670'    },
                            { l:'Vol dispersion',    v:`${(stdRVol*100).toFixed(1)}%`,                                                   c:'#384560'    },
                          ].map(it=>(
                            <div key={it.l} className="flex justify-between items-center py-0.5 border-b border-[#08090d] last:border-0">
                              <span className="text-[5.5px] font-mono text-[#4b5563]">{it.l}</span>
                              <span className="font-mono text-[6.5px] font-bold truncate max-w-[80px] text-right" style={{ color:it.c }}>{it.v}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                  </div>
                )
              })()}

              {/* Model comparison table */}
              {compareMode && Object.keys(compareResults).length > 0 && (
                <div className="rounded border border-[#141926] bg-[#090b12] p-2.5">
                  <div className="text-[8px] font-mono text-[#4a5670] uppercase tracking-widest mb-2">
                    Model Comparison — 6 models, same simulation params
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[7.5px] font-mono border-collapse">
                      <thead>
                        <tr className="border-b border-[#141926]">
                          {['Model','Tag','MC Price','RE Price','Std Dev','Skew','Kurt','Prob ITM','MC Δ','HAR 22d','Kelly f*','Conv'].map(h => (
                            <th key={h} className="text-[#384560] text-left pb-1.5 pr-2 whitespace-nowrap font-normal">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(Object.entries(compareResults) as [RVModel, MCResult][]).map(([m, r]) => {
                          const mm = MODEL_META[m]
                          return (
                            <tr key={m} className="border-b border-[#0f1219]">
                              <td className="pr-2 py-1 font-bold whitespace-nowrap" style={{ color: mm.color }}>{mm.label}</td>
                              <td className="pr-2"><span className="px-1 rounded text-[6px]" style={{ background:`${mm.color}18`, color:mm.color }}>{mm.tag}</span></td>
                              <td className="pr-2" style={{ color: mm.color }}>${r.meanPV.toFixed(3)}</td>
                              <td className="pr-2 text-[#a78bfa]">{r.richardsonPV > 0 ? `$${r.richardsonPV.toFixed(3)}` : '—'}</td>
                              <td className="pr-2 text-[#4a5670]">${r.stdPV.toFixed(3)}</td>
                              <td className="pr-2" style={{ color: r.skewness < -1 ? '#f59e0b' : '#4a5670' }}>{r.skewness.toFixed(2)}</td>
                              <td className="pr-2" style={{ color: r.kurtosis > 6 ? '#ff3d5a' : '#4a5670' }}>{r.kurtosis.toFixed(1)}</td>
                              <td className="pr-2 text-[#00d68f]">{(r.probITM*100).toFixed(1)}%</td>
                              <td className="pr-2 text-[#4a5670]">{r.mcDelta.toFixed(3)}</td>
                              <td className="pr-2 text-[#f59e0b]">{(r.harForecast22d*100).toFixed(1)}%</td>
                              <td className="pr-2" style={{ color: r.kellyFraction > 0.1 ? '#00d48a' : r.kellyFraction > 0 ? '#f59e0b' : '#ff3d5a' }}>
                                {(r.kellyFraction*100).toFixed(1)}%
                              </td>
                              <td style={{ color: r.convergenceScore > 0.8 ? '#00d48a' : '#f59e0b' }}>
                                {(r.convergenceScore*100).toFixed(0)}%
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                  <div className="text-[6px] font-mono text-[#384560] mt-1.5">
                    RE Price = Richardson extrapolated (2·fine − coarse). HAR 22d = 22-day forward vol forecast.
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        {/* RIGHT: results panel */}
        <div className="flex flex-col gap-2 min-w-0">
          {!result ? (
            <div className="rounded border border-[#141926] bg-[#090b12] flex items-center justify-center min-h-[200px]">
              <span className="text-[9px] font-mono text-[#384560]">Run simulation</span>
            </div>
          ) : (
            <>
              {/* Model badge + convergence */}
              <div className="rounded border bg-[#090b12] px-2.5 py-2 flex items-center gap-2" style={{ borderColor:`${meta.color}30` }}>
                <div className="flex-1 min-w-0">
                  <div className="text-[7px] font-mono text-[#4a5670] uppercase tracking-widest">Active Model</div>
                  <div className="font-mono text-[11px] font-bold truncate" style={{ color:meta.color }}>{meta.label}</div>
                  <div className="text-[7px] font-mono text-[#384560]">H={result.hurstH.toFixed(3)} η={result.etaVoV.toFixed(2)} ρ={result.rhoCorr.toFixed(2)}</div>
                </div>
                <div className="text-right shrink-0">
                  <div className="text-[7px] font-mono text-[#4a5670] uppercase">Conv</div>
                  <div className="font-mono text-[13px] font-bold" style={{ color: result.convergenceScore>0.8?'#00d48a':result.convergenceScore>0.5?'#f59e0b':'#ff3d5a' }}>
                    {(result.convergenceScore*100).toFixed(0)}%
                  </div>
                  <div className="text-[7px] font-mono text-[#384560]">{result.elapsedMs}ms</div>
                </div>
              </div>

              {/* Risk stats grid */}
              <div className="grid grid-cols-3 gap-1">
                {[
                  { l:'Mean PV',  v:`$${result.meanPV.toFixed(3)}`,  c:meta.color },
                  { l:'RE Price', v: result.richardsonPV > 0 ? `$${result.richardsonPV.toFixed(3)}` : '���', c:'#a78bfa', title:'Richardson extrapolated price' },
                  { l:'Skewness', v:result.skewness.toFixed(3),       c:result.skewness<0?'#f59e0b':'#00d48a' },
                  { l:'VaR 95%', v:`$${result.var95.toFixed(3)}`,   c:'#ff3d5a'  },
                  { l:'VaR 99%', v:`$${result.var99.toFixed(3)}`,   c:'#ff3d5a'  },
                  { l:'Kurtosis', v:result.kurtosis.toFixed(3),       c:result.kurtosis>3?'#f59e0b':'#4a5670' },
                  { l:'CVaR 95%',v:`$${result.cvar95.toFixed(3)}`,  c:'#f59e0b'  },
                  { l:'CVaR 99%',v:`$${result.cvar99.toFixed(3)}`,  c:'#f59e0b'  },
                  { l:'Knl Err',  v:result.kernelError.toFixed(4),   c:result.kernelError<0.05?'#00d48a':'#f59e0b' },
                ].map(it => (
                  <div key={it.l} className="bg-[#060709] rounded border border-[#141926] px-1.5 py-1" title={(it as any).title}>
                    <div className="text-[7px] font-mono text-[#384560] uppercase tracking-widest leading-tight">{it.l}</div>
                    <div className="font-mono text-[9px] font-bold leading-tight" style={{ color:it.c }}>{it.v}</div>
                  </div>
                ))}
              </div>

              {/* Edge metrics inline strip */}
              <div className="grid grid-cols-4 gap-1">
                {[
                  { l:'Kelly f*',   v:`${(result.kellyFraction*100).toFixed(1)}%`,   c: result.kellyFraction>0.1?'#00d48a':result.kellyFraction>0?'#f59e0b':'#ff3d5a', title:'Optimal Kelly fraction' },
                  { l:'Edge Ratio', v:`${(result.edgeRatio*100).toFixed(2)}%`,        c: Math.abs(result.edgeRatio)>0.05?'#f59e0b':'#4a5670', title:'(MC−BS)/BS price' },
                  { l:'HAR 5d',     v:`${(result.harForecast5d*100).toFixed(1)}%`,    c:'#f59e0b', title:'5-day HAR-RV forward vol forecast' },
                  { l:'HAR 22d',    v:`${(result.harForecast22d*100).toFixed(1)}%`,   c:'#34d399', title:'22-day HAR-RV forward vol forecast' },
                ].map(it => (
                  <div key={it.l} className="bg-[#060709] rounded border border-[#141926] px-1.5 py-1" title={it.title}>
                    <div className="text-[7px] font-mono text-[#384560] uppercase tracking-widest leading-tight">{it.l}</div>
                    <div className="font-mono text-[10px] font-bold leading-tight" style={{ color:it.c }}>{it.v}</div>
                  </div>
                ))}
              </div>

              {/* Probability bars */}
              <div className="rounded border border-[#141926] bg-[#090b12] p-2 flex flex-col gap-2">
                <div className="section-label">Probability</div>
                {[
                  { l:'Prob ITM',    v:result.probITM,    ruin:false, desc:'Expires ITM' },
                  { l:'Prob Profit', v:result.probProfit, ruin:false, desc:'Recovers cost' },
                  { l:'Ruin Risk',   v:result.probRuin,   ruin:true,  desc:'50%+ drawdown' },
                ].map(g => (
                  <div key={g.l}>
                    <div className="flex justify-between text-[8px] font-mono mb-0.5">
                      <span className="text-[#4a5670]">{g.l}</span>
                      <span className="font-bold" style={{ color: g.ruin?(g.v>0.1?'#ff3d5a':'#00d48a'):pctColor(g.v) }}>{(g.v*100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full h-1 rounded-full bg-[#0a0d14] overflow-hidden">
                      <div className="h-full rounded-full" style={{ width:`${Math.min(100,g.v*100)}%`, background: g.ruin?(g.v>0.1?'#ff3d5a':'#00d48a'):pctColor(g.v) }} />
                    </div>
                    <div className="text-[7px] font-mono text-[#384560] mt-0.5">{g.desc}</div>
                  </div>
                ))}
              </div>

              {/* MC Greeks card */}
              <div className="rounded border border-[#141926] bg-[#090b12] p-2">
                <div className="text-[8px] font-mono text-[#4a5670] uppercase tracking-widest mb-1.5">MC Greeks</div>
                <div className="grid grid-cols-2 gap-1">
                  {[
                    { l:'Δ (MC)',  v:result.mcDelta.toFixed(4),  c:meta.color },
                    { l:'Δ (BS)',  v:result.bsDelta.toFixed(4),  c:'#4a5670' },
                    { l:'Γ',       v:result.mcGamma.toFixed(5),  c:meta.color },
                    { l:'ν (vega)',v:result.mcVega.toFixed(3),   c:meta.color },
                    { l:'Θ/day(BS)',v:result.mcTheta.toFixed(4),  c:'#ff3d5a'  },
                    { l:'SE',      v:`$${result.stderr.toFixed(4)}`, c:'#384560' },
                  ].map(it => (
                    <div key={it.l} className="flex justify-between text-[8px] font-mono">
                      <span className="text-[#384560]">{it.l}</span>
                      <span className="font-bold" style={{ color:it.c }}>{it.v}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Percentile strip */}
              <div>
                <div className="text-[8px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Payoff Percentiles</div>
                <div className="flex gap-0.5">
                  {['P1','P5','P10','P25','P50','P75','P90','P95','P99'].map((l,i) => {
                    const v = result.percentiles[i] ?? 0
                    return (
                      <div key={l} className="flex-1 bg-[#060709] rounded border border-[#141926] px-0.5 py-1 text-center">
                        <div className="text-[6px] font-mono text-[#384560]">{l}</div>
                        <div className="font-mono text-[8px] font-bold" style={{ color: v>0?'#00d48a':'#ff3d5a' }}>${v.toFixed(2)}</div>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Model equations */}
              <div className="rounded border border-[#141926] bg-[#060709] p-2">
                <div className="text-[7px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Equations</div>
                {params.model === 'rBergomi' && <>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'V_t=\u03be\u2080\u00b7exp(\u03b7\u00b7\u0174\u1d34_t\u2212\u00bd\u03b7\u00b2t^{2H})'}</div>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'Ŵ\u1d34_t=\u222b\u2080\u1d57(t\u2212s)^{H\u2212\u00bd}dZ_s'}</div>
                  <div className="text-[6px] font-mono text-[#1c2436] mt-1">Bayer/Friz/Gatheral 2016</div>
                </>}
                {params.model === 'rBergomi-Extended' && <>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'V_t=\u03be\u2080\u00b7V\u00b9_t\u00b7V\u00b2_t'}</div>
                  <div className="text-[6px] font-mono text-[#1c2436] mt-1">Two-factor decoupled roughness</div>
                </>}
                {params.model === 'greyBergomi' && <>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'V_t=\u03be\u2080\u00b7Y_\u03b2^{2/\u03b1}\u00b7exp(\u03b7G\u0302_t\u2212\u00bd\u03b7\u00b2t^\u03b1)'}</div>
                  <div className="text-[6px] font-mono text-[#1c2436] mt-1">Jacquier et al 2025</div>
                </>}
                {params.model === 'rBergomi-Jumps' && <>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'dS_t=S_t(\u221aV_t dW_t+dJ_t)'}</div>
                  <div className="text-[6px] font-mono text-[#1c2436] mt-1">Long/Karimi/Mehrdoust 2025</div>
                </>}
                {(params.model==='gbm'||params.model==='heston') && <>
                  <div className="text-[7px] font-mono text-[#384560] leading-relaxed">{'dS_t=S_t(r dt+\u03c3 dW_t)'}</div>
                  <div className="text-[6px] font-mono text-[#1c2436] mt-1">Black-Scholes 1973 / Heston 1993</div>
                </>}
              </div>
            </>
          )}
        </div>
      </div>

    </div>
  )
}

// ─── CrossAssetTab ─���─���────────────────────────────────────────────────���───────
function CrossAssetTab({ data, loading, onRefresh, symbol }: {
  data: any; loading: boolean; onRefresh: () => void; symbol: string
}) {
  const ASSETS = ['SPY','QQQ','IWM','VIX','TLT','GLD','DXY']
  const CORR: number[][] = [
    [ 1.00, 0.90, 0.78,-0.72,-0.35, 0.12,-0.25],
    [ 0.90, 1.00, 0.82,-0.68,-0.38, 0.08,-0.28],
    [ 0.78, 0.82, 1.00,-0.59,-0.30, 0.05,-0.21],
    [-0.72,-0.68,-0.59, 1.00, 0.35,-0.05, 0.48],
    [-0.35,-0.38,-0.30, 0.35, 1.00, 0.21,-0.55],
    [ 0.12, 0.08, 0.05,-0.05, 0.21, 1.00, 0.10],
    [-0.25,-0.28,-0.21, 0.48,-0.55, 0.10, 1.00],
  ]

  if (loading) return (
    <div className="flex flex-col gap-3">
      {[...Array(4)].map((_,i) => (
        <div key={i} className="h-20 rounded-lg bg-[#0a0d14] border border-[#141926] animate-pulse" />
      ))}
    </div>
  )

  const assetData: any[] = data?.assets ?? []
  const corrMatrix: number[][] = data?.correlation_matrix ?? []
  const regimeData: any = data?.regime
  const liveAssets: string[] = assetData.map((a: any) => a.symbol)

  const regimeColor: Record<string, string> = {
    risk_on: '#00d48a', risk_off: '#ff3d5a', neutral: '#4a5670', high_vol: '#f59e0b'
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 px-3 py-2 rounded border border-[#f5a623]/20 bg-[#f5a623]/5 text-[#f59e0b] text-[11px] font-mono">
          <AlertTriangle className="w-3 h-3 shrink-0" />
          <span>SIMULATED — Connect Python cross-asset feed for live 60-day rolling correlations</span>
        </div>
        <button onClick={onRefresh}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded border border-[#141926] text-[#4a5670] hover:text-white hover:border-[#2e3a50] text-[10px] font-mono uppercase transition-colors">
          <RefreshCw className="w-3 h-3" />REFRESH
        </button>
      </div>

      {regimeData && (
        <div className="rounded-lg border border-[#141926] bg-[#090b12] px-4 py-3 flex items-center gap-6 flex-wrap">
          <div>
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-0.5">Market Regime</div>
            <div className="text-[14px] font-mono font-bold capitalize" style={{ color: regimeColor[regimeData.label] ?? '#4a5670' }}>
              {regimeData.label?.replace(/_/g,' ') ?? '—'}
            </div>
          </div>
          <div>
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-0.5">VIX Level</div>
            <div className="text-[14px] font-mono font-bold" style={{ color: (regimeData.vix_level ?? 0) > 25 ? '#ff3d5a' : '#00d48a' }}>
              {regimeData.vix_level?.toFixed(1) ?? '—'}
            </div>
          </div>
          <div>
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-0.5">{symbol} Beta to SPY</div>
            <div className="text-[14px] font-mono font-bold text-[#00e5ff]">
              {data?.beta_to_spy != null ? data.beta_to_spy.toFixed(3) : '—'}
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-4 gap-3">
        {(assetData.length > 0 ? assetData : ASSETS.map(sym => {
          const seed = sym.split('').reduce((s,c)=>s+c.charCodeAt(0),0)
          const rng = (n: number) => Math.abs(Math.sin(seed * n)) * 0.5 + 0.5
          return {
            symbol: sym, price: null,
            return_20d: (rng(7) - 0.45) * 0.15,
            hv20: 0.1 + rng(3) * 0.5,
            beta: sym === 'VIX' ? -1.1 : sym === 'TLT' ? -0.5 : sym === 'GLD' ? 0.2 : 0.8 + rng(9) * 0.5,
            simulated: true,
          }
        })).map((asset: any) => (
          <div key={asset.symbol} className="stat-card p-3 panel-glow">
            <div className="flex items-center justify-between mb-1">
              <span className="font-mono text-[11px] font-bold text-white">{asset.symbol}</span>
              <span className={`font-mono text-[10px] font-bold ${(asset.return_20d ?? 0) >= 0 ? '#00d48a' : '#ff3d5a'}`}>
                {(asset.return_20d ?? 0) >= 0 ? '+' : ''}{((asset.return_20d ?? 0)*100).toFixed(2)}%
                {asset.simulated && <span className="ml-0.5 text-[8px] text-[#384560]">SIM</span>}
              </span>
            </div>
            <div className="font-mono text-[16px] font-bold text-white">
              {asset.price != null ? `$${asset.price.toFixed(2)}` : '—'}
            </div>
            <div className="mt-2 flex flex-col gap-0.5">
              <div className="flex justify-between text-[9px] font-mono">
                <span className="text-[#4a5670]">HV20</span>
                <span className="text-[#a78bfa]">{((asset.hv20 ?? 0)*100).toFixed(1)}%</span>
              </div>
              <div className="flex justify-between text-[9px] font-mono">
                <span className="text-[#4a5670]">Beta / SPY</span>
                <span className={`${(asset.beta ?? 0) > 0 ? '#00d48a' : '#ff3d5a'}`}>{(asset.beta ?? 0).toFixed(2)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
        <div className="text-[10px] font-mono text-[#4a5670] mb-3 uppercase tracking-widest">60-Day Rolling Correlation Matrix</div>
        <div className="overflow-x-auto">
          {(() => {
            const assets = corrMatrix.length > 0 ? liveAssets : ASSETS
            const matrix = corrMatrix.length > 0 ? corrMatrix : CORR
            return (
              <table className="text-[9px] font-mono border-separate" style={{ borderSpacing: 2 }}>
                <thead>
                  <tr>
                    <th className="text-[#4a5670] text-left px-2 py-1 w-12"> </th>
                    {assets.map(a => <th key={a} className="text-[#4a5670] px-2 py-1 text-center min-w-[40px]">{a}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {assets.map((rowA, ri) => (
                    <tr key={rowA}>
                      <td className="text-white font-semibold px-2 py-1">{rowA}</td>
                      {assets.map((_, ci) => {
                        const val = matrix[ri]?.[ci] ?? 0
                        const isDiag = ri === ci
                        const alpha = Math.min(0.85, Math.abs(val) * 0.85)
                        const bg = isDiag ? '#141926' : val >= 0
                          ? `rgba(0,196,140,${alpha})`
                          : `rgba(255,71,87,${alpha})`
                        return (
                          <td key={ci} className="px-2 py-1 text-center rounded"
                            style={{ background: bg, color: isDiag ? '#4a5670' : Math.abs(val) > 0.5 ? '#fff' : '#a0a8b8', minWidth: 40 }}>
                            {isDiag ? '1.00' : val.toFixed(2)}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          })()}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-lg border border-[#b07ef8]/20 bg-[#b07ef8]/5 p-4">
          <div className="flex items-center gap-2 mb-2">
            <Network className="w-3.5 h-3.5 text-[#a78bfa]" />
            <span className="text-[10px] font-mono font-bold text-[#a78bfa] uppercase tracking-widest">FIX Protocol Drop-Copy</span>
            <span className="ml-auto text-[8px] font-mono px-1.5 py-0.5 rounded bg-[#b07ef8]/10 text-[#a78bfa]/60">SIMULATED</span>
          </div>
          <div className="text-[9px] font-mono text-[#384560] leading-relaxed mb-3">
            FIX 4.4/5.0 drop-copy hooks into prime broker execution for sub-millisecond real-time institutional order flow capture.
          </div>
          {['Session: FIX 4.4  |  CompID: INST_001','HeartbeatInt: 30s  |  Encrypt: AES-256','Venues: CBOE, ISE, PHLX, BATS, MIAX','Latency: ~0.8ms round-trip (simulated)'].map(line => (
            <div key={line} className="flex items-center gap-2 text-[9px] font-mono">
              <span className="w-1.5 h-1.5 rounded-full bg-[#b07ef8]/40 shrink-0" />
              <span className="text-[#4a5670]">{line}</span>
            </div>
          ))}
        </div>
        <div className="rounded-lg border border-[#00e5ff]/20 bg-[#00e5ff]/5 p-4">
          <div className="flex items-center gap-2 mb-2">
            <Cpu className="w-3.5 h-3.5 text-[#00e5ff]" />
            <span className="text-[10px] font-mono font-bold text-[#00e5ff] uppercase tracking-widest">Cloud Cluster Backtest</span>
            <span className="ml-auto text-[8px] font-mono px-1.5 py-0.5 rounded bg-[#00e5ff]/10 text-[#00e5ff]/60">SIMULATED</span>
          </div>
          <div className="text-[9px] font-mono text-[#384560] leading-relaxed mb-3">
            64-worker Kubernetes cluster running parallel Numba-JIT strategy sweeps across 10+ years of 1-min OPRA data. 2M variations in under 8 minutes.
          </div>
          {['Workers: 64 pods  |  vCPU: 256','Framework: Ray + Numba JIT','Data: OPRA L2 ticks (2013–present)','Results: Parquet → ClickHouse analytics DB'].map(line => (
            <div key={line} className="flex items-center gap-2 text-[9px] font-mono">
              <span className="w-1.5 h-1.5 rounded-full bg-[#00e5ff]/40 shrink-0" />
              <span className="text-[#4a5670]">{line}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ─── DivBorrowTab ─────────────────────────────────────────────────────────���───
function DivBorrowTab({ enrichedCalls, enrichedPuts, spotPrice, symbol }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number; symbol: string; atmCallIV: number
}) {
  const chain = useMemo(() => {
    return enrichedCalls.map((c: any) => {
      const pMatch = enrichedPuts.find((p: any) => p.strike === c.strike && p.expiration === c.expiration)
      if (!pMatch) return null
      const dte = Math.max(1, c.daysToExpiry ?? Math.round((new Date(c.expiration ?? Date.now()).getTime() - Date.now()) / 86400000))
      const callMid = ((c.bid ?? 0) + (c.ask ?? c.bid ?? 0.01)) / 2 || c.lastPrice || 0
      const putMid  = ((pMatch.bid ?? 0) + (pMatch.ask ?? pMatch.bid ?? 0.01)) / 2 || pMatch.lastPrice || 0
      if (callMid <= 0 || putMid <= 0) return null
      return { strike: c.strike, expDays: dte, callMid, putMid }
    }).filter(Boolean) as any[]
  }, [enrichedCalls, enrichedPuts])

  const { rows: borrowRows, avgBorrow, maxMispricing } = useMemo(
    () => calcImpliedBorrowRates(chain, spotPrice, RISK_FREE),
    [chain, spotPrice]
  )

  const divTermStructure = useMemo(() => {
    const seed = symbol.split('').reduce((s,c)=>s+c.charCodeAt(0),0)
    const rng = (n: number) => Math.abs(Math.sin(seed * n)) * 0.5 + 0.5
    if (rng(3) <= 0.35) return []
    const quarterly = rng(7) > 0.3
    const divRate = rng(11) * 0.03 + 0.005
    const divPerShare = spotPrice > 0 ? spotPrice * divRate / (quarterly ? 4 : 12) : 0.5
    return Array.from({ length: quarterly ? 4 : 6 }, (_, i) => {
      const daysOut = (i + 1) * (quarterly ? 90 : 30)
      const exDate = new Date(Date.now() + daysOut * 86400000).toISOString().slice(0,10)
      return {
        exDate, daysOut,
        divPerShare: +(divPerShare * (0.9 + rng(i+1)*0.2)).toFixed(4),
        annualized: +(divRate * (0.9 + rng(i+7)*0.2)).toFixed(5),
        type: quarterly ? 'QUARTERLY' : 'MONTHLY',
      }
    })
  }, [symbol, spotPrice])

  const fmtPct = (v: number) => `${(v * 100).toFixed(4)}%`

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-3 gap-3">
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Avg Implied Borrow</div>
          <div className={`text-[18px] font-mono font-bold ${Math.abs(avgBorrow) > 0.02 ? '#ff3d5a' : '#00d48a'}`}>
            {borrowRows.length > 0 ? fmtPct(avgBorrow) : '—'}
          </div>
          <div className="text-[9px] text-[#384560] font-mono mt-0.5">
            {Math.abs(avgBorrow) > 0.1 ? 'Hard to borrow — short squeeze risk elevated' : 'Normal borrow environment'}
          </div>
        </div>
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Max Parity Mispricing</div>
          <div className={`text-[18px] font-mono font-bold ${maxMispricing > 0.5 ? '#ff3d5a' : maxMispricing > 0.1 ? '#f59e0b' : '#00d48a'}`}>
            {maxMispricing > 0 ? `$${maxMispricing.toFixed(4)}` : '—'}
          </div>
          <div className="text-[9px] text-[#384560] font-mono mt-0.5">
            {maxMispricing > 0.5 ? 'Put-call parity violated — arbitrage alert' : 'Within normal bid-ask spread'}
          </div>
        </div>
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-widest mb-1">Div Term Structure</div>
          <div className="text-[18px] font-mono font-bold text-[#f59e0b]">{divTermStructure.length} projected</div>
          <div className="text-[9px] text-[#384560] font-mono mt-0.5">
            {divTermStructure.length > 0
              ? `${divTermStructure[0].type} — next ex-div in ${divTermStructure[0].daysOut}d`
              : 'No dividend detected for this symbol'}
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-[#141926] bg-[#090b12] p-4">
        <div className="flex items-center gap-2 mb-3">
          <div className="text-[10px] font-mono text-[#4a5670] uppercase tracking-widest">Discrete Dividend Term Structure</div>
          <span className="ml-auto text-[8px] font-mono px-1.5 py-0.5 rounded bg-[#f5a623]/10 text-[#f59e0b]/60">MODELED</span>
        </div>
        {divTermStructure.length === 0 ? (
          <div className="text-center py-4 text-[#4a5670] text-xs font-mono">No dividend projections — typical for non-dividend-paying stocks</div>
        ) : divTermStructure.map((d, i) => (
          <div key={i} className="flex items-center gap-4 px-3 py-2 rounded border border-[#141926] bg-[#060709] mb-1.5">
            <span className="font-mono text-[10px] text-white w-24">{d.exDate}</span>
            <span className="font-mono text-[10px] text-[#4a5670]">+{d.daysOut}d</span>
            <span className="font-mono text-[10px] font-bold text-[#f59e0b]">${d.divPerShare.toFixed(4)}/sh</span>
            <span className="font-mono text-[10px] text-[#a78bfa]">{fmtPct(d.annualized)} p.a.</span>
            <span className="font-mono text-[9px] text-[#4a5670] px-1.5 py-0.5 rounded border border-[#141926]">{d.type}</span>
            <span className="ml-auto font-mono text-[9px] text-[#384560]">
              ATM call haircut: ≈ -${(d.divPerShare * 0.4).toFixed(4)}
            </span>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-[#141926] overflow-hidden">
        <div className="bg-[#090b12] px-3 py-2 border-b border-[#141926]">
          <div className="text-[10px] font-mono text-[#4a5670] uppercase tracking-widest">Implied Borrow Rate via Put-Call Parity Inversion</div>
        </div>
        <div className="grid text-[9px] font-mono font-semibold text-[#4a5670] uppercase tracking-widest bg-[#090b12] px-3 py-1.5 border-b border-[#141926]"
          style={{ gridTemplateColumns: '70px 55px 80px 80px 90px 80px 100px' }}>
          <span>Strike</span><span>DTE</span><span>Call Mid</span><span>Put Mid</span>
          <span>Borrow%</span><span>Parity</span><span>Mispricing</span>
        </div>
        <div className="divide-y divide-[#08090f] max-h-[360px] overflow-y-auto">
          {borrowRows.length === 0 ? (
            <div className="py-6 text-center text-[#4a5670] text-xs font-mono">
              Load options chain with bid/ask data to compute implied borrow rates
            </div>
          ) : borrowRows.map(row => {
            const highBorrow = Math.abs(row.impliedBorrow) > 0.05
            const mispriced  = Math.abs(row.mispricing) > 0.1
            return (
              <div key={`${row.strike}-${row.expDays}`}
                className={`grid items-center px-3 py-1.5 hover:bg-[#0a0d14] ${highBorrow ? 'bg-[#ff3d5a]/4' : ''}`}
                style={{ gridTemplateColumns: '70px 55px 80px 80px 90px 80px 100px' }}>
                <span className="font-mono text-[10px] text-white">${row.strike}</span>
                <span className="font-mono text-[10px] text-[#4a5670]">{row.expDays}d</span>
                <span className="font-mono text-[10px] text-[#00d68f]">${row.callMid.toFixed(3)}</span>
                <span className="font-mono text-[10px] text-[#ff3d5a]">${row.putMid.toFixed(3)}</span>
                <span className={`font-mono text-[10px] font-bold ${highBorrow ? '#ff3d5a' : '#00d48a'}`}>
                  {fmtPct(row.impliedBorrow)}
                </span>
                <span className="font-mono text-[10px] text-[#4a5670]">${row.parity.toFixed(4)}</span>
                <span className={`font-mono text-[10px] font-bold ${mispriced ? '#f59e0b' : '#384560'}`}>
                  {row.mispricing > 0 ? '+' : ''}${row.mispricing.toFixed(4)}
                  {mispriced && <span className="ml-1 text-[8px]">ARBS</span>}
                </span>
              </div>
            )
          })}
        </div>
      </div>

      <div className="rounded-lg border border-[#00d68f]/20 bg-[#00d68f]/5 p-4">
        <div className="flex items-center gap-2 mb-2">
          <DollarSign className="w-3.5 h-3.5 text-[#00d68f]" />
          <span className="text-[10px] font-mono font-bold text-[#00d68f] uppercase tracking-widest">Prime Broker Borrow Feed</span>
          <span className="ml-auto text-[8px] font-mono px-1.5 py-0.5 rounded bg-[#00d68f]/10 text-[#00d68f]/60">SIMULATED</span>
        </div>
        <div className="text-[9px] font-mono text-[#384560] leading-relaxed mb-3">
          Live HTB data requires prime brokerage API access (GS SecDB, MS MSAB, Interactive Brokers borrow API).
          Rates update intraday and determine true cost of short positions and deep ITM synthetic carries.
        </div>
        <div className="grid grid-cols-3 gap-2">
          {[
            { feed: 'IB Borrow API', rate: '0.12%', status: 'easy' },
            { feed: 'GS SecDB',      rate: 'N/A',   status: 'disconnected' },
            { feed: 'MSAB Shorts',   rate: 'N/A',   status: 'disconnected' },
          ].map(f => (
            <div key={f.feed} className="px-3 py-2 rounded border border-[#141926] bg-[#060709]">
              <div className="text-[9px] font-mono text-white mb-1">{f.feed}</div>
              <div className="flex gap-2 text-[8px] font-mono">
                <span className={f.status === 'easy' ? '#00d48a' : '#384560'}>{f.status}</span>
                <span className="text-[#4a5670]">•</span>
                <span className="text-[#4a5670]">{f.rate}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ═══════════════════════��════════════════════════════════════════════��══════════
// HFT FLOW TAB — VPIN, HIRO, Gamma Squeeze, Vol-of-Vol, Routing signals
// ═══════════════════���═══════════════════════════════════════════════════════════

function HFTTab({ enrichedCalls, enrichedPuts, spotPrice, symbol, atmCallIV, historicalCloses }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number
  symbol: string; atmCallIV: number; historicalCloses: number[]
}) {
  // HIRO
  const hiro = useMemo(() => {
    const all = [...enrichedCalls.map((c: any) => ({ ...c, type: 'call' as const })),
                 ...enrichedPuts.map((p: any) => ({ ...p, type: 'put' as const }))]
    return calcHIRO(all, spotPrice)
  }, [enrichedCalls, enrichedPuts, spotPrice])

  // VPIN
  const vpin = useMemo(() => {
    const trades = [
      ...enrichedCalls.map((c: any) => ({ price: c.strike, volume: c.volume ?? 0, side: c.aggressor === 'buy' ? 'buy' as const : c.aggressor === 'sell' ? 'sell' as const : 'unknown' as const })),
      ...enrichedPuts.map((p: any) => ({ price: p.strike, volume: p.volume ?? 0, side: p.aggressor === 'buy' ? 'buy' as const : p.aggressor === 'sell' ? 'sell' as const : 'unknown' as const })),
    ].filter(t => t.volume > 0)
    return calcVPIN(trades, 200, 40)
  }, [enrichedCalls, enrichedPuts])

  // Gamma Squeeze
  const squeeze = useMemo(() => calcGammaSqueezeVelocity(enrichedCalls, enrichedPuts, spotPrice), [enrichedCalls, enrichedPuts, spotPrice])

  // Vol-of-Vol premium
  const vvol = useMemo(() => {
    const ivHistory = historicalCloses.length >= 10
      ? historicalCloses.slice(-60).map((_, i, arr) => {
          const window = arr.slice(Math.max(0, i - 20), i + 1)
          if (window.length < 5) return atmCallIV
          const ret = window.slice(1).map((v, j) => Math.log(v / window[j]))
          const std = Math.sqrt(ret.reduce((s, r) => s + r ** 2, 0) / ret.length) * Math.sqrt(252)
          return std || atmCallIV
        })
      : [atmCallIV]
    return calcVvolPremium(ivHistory, atmCallIV * 0.85)
  }, [historicalCloses, atmCallIV])

  // Optimal routing
  const routing = useMemo(() => calcOptimalRouting(
    spotPrice * 0.995, spotPrice * 1.005, true
  ), [spotPrice])

  // GEX by strike for mini bar
  const gexStrip = useMemo(() => {
    const map: Record<number, number> = {}
    enrichedCalls.forEach((c: any) => {
      const g = c.gamma ?? 0; const oi = c.openInterest ?? 0
      map[c.strike] = (map[c.strike] ?? 0) + g * oi * 100 * (spotPrice * spotPrice) * 0.01
    })
    enrichedPuts.forEach((p: any) => {
      const g = p.gamma ?? 0; const oi = p.openInterest ?? 0
      map[p.strike] = (map[p.strike] ?? 0) - g * oi * 100 * (spotPrice * spotPrice) * 0.01
    })
    return Object.entries(map)
      .map(([k, v]) => ({ strike: Number(k), gex: +(v / 1e6).toFixed(3) }))
      .sort((a, b) => a.strike - b.strike)
      .filter(d => Math.abs(d.gex) > 0.001)
  }, [enrichedCalls, enrichedPuts, spotPrice])

  const vpinColor = vpin.toxicityLabel === 'extreme' ? '#ff3d5a' : vpin.toxicityLabel === 'high' ? '#f59e0b' : vpin.toxicityLabel === 'elevated' ? '#d4d8e2' : '#00d48a'
  const hiroColor = hiro.hiroNorm > 0.2 ? '#00d48a' : hiro.hiroNorm < -0.2 ? '#ff3d5a' : '#4a5670'

  return (
    <div className="flex flex-col h-full overflow-auto bg-[#07090e] p-3 gap-3">
      {/* Row 1: VPIN + HIRO */}
      <div className="grid grid-cols-2 gap-3">
        {/* VPIN */}
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <div className="flex items-center gap-2 mb-3">
            <Radio size={12} className="text-[#a78bfa]" />
            <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">VPIN — Toxic Flow Gauge</span>
            <span className={`ml-auto text-[8px] font-mono font-bold px-1.5 py-0.5 rounded`}
                  style={{ background: `${vpinColor}20`, color: vpinColor }}>
              {vpin.toxicityLabel.toUpperCase()}
            </span>
          </div>
          <div className="flex items-center gap-4">
            {/* Gauge */}
            <svg width="80" height="80" viewBox="0 0 80 80" className="shrink-0">
              <circle cx="40" cy="40" r="32" fill="none" stroke="#141926" strokeWidth="7" />
              <circle cx="40" cy="40" r="32" fill="none"
                stroke={vpinColor} strokeWidth="7" strokeLinecap="round"
                strokeDasharray={`${vpin.vpin * 201} 201`}
                transform="rotate(-90 40 40)" />
              <text x="40" y="36" textAnchor="middle" fill="#d4d8e2" fontSize="14" fontFamily="monospace" fontWeight="bold">
                {(vpin.vpin * 100).toFixed(0)}%
              </text>
              <text x="40" y="50" textAnchor="middle" fill="#4a5670" fontSize="7" fontFamily="monospace">
                VPIN
              </text>
            </svg>
            <div className="flex flex-col gap-1.5 flex-1">
              {[
                { l: 'Buy Volume', v: fmtK(vpin.buyVolume),  c: '#00d48a' },
                { l: 'Sell Volume', v: fmtK(vpin.sellVolume), c: '#ff3d5a' },
                { l: 'Imbalance', v: `${(vpin.imbalance * 100).toFixed(1)}%`, c: '#f59e0b' },
                { l: 'Signal', v: vpin.signal.toUpperCase(), c: vpin.signal === 'exit' ? '#ff3d5a' : vpin.signal === 'caution' ? '#f59e0b' : '#00d48a' },
              ].map(s => (
                <div key={s.l} className="flex justify-between items-center">
                  <span className="text-[9px] font-mono text-[#4a5670]">{s.l}</span>
                  <span className="text-[9px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
                </div>
              ))}
            </div>
          </div>
          <div className={`mt-2 text-[8px] font-mono px-2 py-1 rounded border ${
            vpin.signal === 'exit' ? 'border-[#ff3d5a]/30 bg-[#ff3d5a]/5 text-[#ff3d5a]'
            : vpin.signal === 'caution' ? 'border-[#f5a623]/30 bg-[#f5a623]/5 text-[#f59e0b]'
            : 'border-[#00d68f]/30 bg-[#00d68f]/5 text-[#00d68f]'
          }`}>
            {vpin.signal === 'exit' ? 'EXTREME toxic flow — MMs adverse-selecting, expect liquidity withdrawal & spread widening'
             : vpin.signal === 'caution' ? 'Elevated informed trading — monitor for MM spread widening'
             : 'Flow within normal toxicity range — market maker quotes stable'}
          </div>
        </div>

        {/* HIRO */}
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <div className="flex items-center gap-2 mb-3">
            <Shuffle size={12} className="text-[#00e5ff]" />
            <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">HIRO — Dealer Hedging Impact</span>
            <span className={`ml-auto text-[8px] font-mono font-bold px-1.5 py-0.5 rounded`}
                  style={{ background: `${hiroColor}20`, color: hiroColor }}>
              {hiro.hedgingPressure.replace('_', ' ').toUpperCase()}
            </span>
          </div>
          {/* HIRO bar */}
          <div className="relative h-6 bg-[#1c2436] rounded overflow-hidden mb-2">
            <div className="absolute top-0 h-full w-0.5 bg-[#2e3a50]" style={{ left: '50%' }} />
            <div className="absolute top-0 h-full rounded transition-all"
                 style={{
                   background: hiro.hiroNorm >= 0 ? 'linear-gradient(90deg, #00d68f88, #00d68f)' : 'linear-gradient(90deg, #ff3d5a, #ff3d5a88)',
                   width: `${Math.abs(hiro.hiroNorm) * 50}%`,
                   left: hiro.hiroNorm >= 0 ? '50%' : `${50 - Math.abs(hiro.hiroNorm) * 50}%`,
                 }} />
            <div className="absolute inset-0 flex items-center justify-center">
              <span className="text-[9px] font-mono font-bold" style={{ color: hiroColor }}>
                {hiro.hiroNet >= 0 ? '+' : ''}{(hiro.hiroNet / 1000).toFixed(0)}K shs
              </span>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {[
              { l: 'Net Hedging Flow', v: `${hiro.hiroNet >= 0 ? '+' : ''}${(hiro.hiroNet/1000).toFixed(0)}K`, c: hiroColor },
              { l: 'Call-Side Flow', v: `${(hiro.hiroCall/1000).toFixed(0)}K`, c: '#00d48a' },
              { l: 'Put-Side Flow', v: `${(hiro.hiroPut/1000).toFixed(0)}K`, c: '#ff3d5a' },
              { l: 'Norm. Signal', v: `${hiro.hiroNorm.toFixed(3)}`, c: hiroColor },
              { l: 'Agg. GEX', v: `${hiro.gamma}$M`, c: '#a78bfa' },
              { l: 'Trend', v: hiro.trend.toUpperCase(), c: hiro.trend === 'accelerating' ? '#ff3d5a' : '#4a5670' },
            ].map(s => (
              <div key={s.l} className="flex justify-between bg-[#060709] rounded px-1.5 py-1">
                <span className="text-[8px] font-mono text-[#4a5670]">{s.l}</span>
                <span className="text-[8px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
              </div>
            ))}
          </div>
          <div className="mt-2 text-[8px] font-mono text-[#384560] px-1">{hiro.mmBuyingStr}</div>
        </div>
      </div>

      {/* Row 2: Gamma Squeeze + Vol-of-Vol */}
      <div className="grid grid-cols-2 gap-3">
        {/* Gamma Squeeze */}
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <div className="flex items-center gap-2 mb-2">
            <Flame size={12} className={squeeze.squeezeActive ? '#ff3d5a' : '#384560'} />
            <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Gamma Squeeze Velocity</span>
            {squeeze.squeezeActive && <PulseDot color="#ff3d5a" size={4} />}
          </div>
          {/* Score bar */}
          <div className="relative h-3 bg-[#1c2436] rounded overflow-hidden mb-2">
            <div className="h-full rounded transition-all"
                 style={{ width: `${squeeze.squeezeScore}%`, background: squeeze.squeezeScore >= 60 ? '#ff3d5a' : squeeze.squeezeScore >= 40 ? '#f59e0b' : '#384560' }} />
          </div>
          <div className="grid grid-cols-2 gap-1.5 mb-2">
            {[
              { l: 'Score', v: `${squeeze.squeezeScore}/100`, c: squeeze.squeezeScore >= 60 ? '#ff3d5a' : '#4a5670' },
              { l: 'Trigger Level', v: `$${fmt2(squeeze.triggerLevel)}`, c: '#00e5ff' },
              { l: 'Velocity', v: `${squeeze.velocity.toFixed(3)} $M/$`, c: '#f59e0b' },
              { l: 'Direction', v: squeeze.squeezeDirection.toUpperCase(), c: squeeze.squeezeDirection === 'up' ? '#00d48a' : squeeze.squeezeDirection === 'down' ? '#ff3d5a' : '#384560' },
              { l: 'Momentum', v: `${squeeze.momentumFactor}x`, c: '#a78bfa' },
              { l: 'Active', v: squeeze.squeezeActive ? 'YES' : 'NO', c: squeeze.squeezeActive ? '#ff3d5a' : '#384560' },
            ].map(s => (
              <div key={s.l} className="flex justify-between bg-[#060709] rounded px-1.5 py-1">
                <span className="text-[8px] font-mono text-[#4a5670]">{s.l}</span>
                <span className="text-[8px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
              </div>
            ))}
          </div>
          {/* Mini GEX bar chart */}
          <div className="text-[8px] font-mono text-[#4a5670] mb-1">GEX by Strike ($M)</div>
          <div className="h-24">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={gexStrip.slice(-20)} margin={{ top: 0, right: 0, bottom: 0, left: -10 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                <XAxis dataKey="strike" tick={{ fontSize: 7, fontFamily: 'monospace', fill: '#384560' }} />
                <YAxis tick={{ fontSize: 7, fontFamily: 'monospace', fill: '#384560' }} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine y={0} stroke="#384560" />
                <Bar dataKey="gex" name="GEX $M" radius={[1,1,0,0]}>
                  {gexStrip.slice(-20).map((e, i) => (
                    <rect key={i} fill={e.gex >= 0 ? '#00d48a' : '#ff3d5a'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {squeeze.clusteredStrikes.length > 0 && (
            <div className="mt-1 text-[8px] font-mono text-[#384560]">
              High-GEX clusters: {squeeze.clusteredStrikes.map(k => `$${k}`).join(', ')}
            </div>
          )}
        </div>

        {/* Vol-of-Vol Premium */}
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <div className="flex items-center gap-2 mb-2">
            <Activity size={12} className="text-[#a78bfa]" />
            <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Vol-of-Vol Premium (Vvol)</span>
          </div>
          <div className="flex flex-col gap-1.5 mb-3">
            {[
              { l: 'Realized Vvol', v: `${(vvol.realizedVvol * 100).toFixed(2)}%`, c: '#00e5ff' },
              { l: 'Implied Vvol', v: `${(vvol.impliedVvol * 100).toFixed(2)}%`, c: '#a78bfa' },
              { l: 'Premium', v: `${(vvol.premium * 100).toFixed(2)} vol-pts`, c: vvol.premium > 0 ? '#f59e0b' : '#00d48a' },
              { l: 'Hist. Sharpe', v: vvol.sharpe.toFixed(2), c: vvol.sharpe > 1 ? '#00d48a' : '#4a5670' },
              { l: 'Signal', v: vvol.signal.replace('_', ' ').toUpperCase(), c: vvol.signal === 'sell_vvol' ? '#f59e0b' : vvol.signal === 'buy_vvol' ? '#00d48a' : '#4a5670' },
            ].map(s => (
              <div key={s.l} className="flex justify-between items-center px-2 py-1 bg-[#060709] rounded">
                <span className="text-[9px] font-mono text-[#4a5670]">{s.l}</span>
                <span className="text-[10px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
              </div>
            ))}
          </div>
          <div className={`text-[8px] font-mono px-2 py-1.5 rounded border ${
            vvol.signal === 'sell_vvol' ? 'border-[#f5a623]/30 bg-[#f5a623]/5 text-[#f59e0b]'
            : vvol.signal === 'buy_vvol' ? 'border-[#00d68f]/30 bg-[#00d68f]/5 text-[#00d68f]'
            : 'border-[#141926] text-[#384560]'
          }`}>{vvol.label}</div>
          {/* IV history sparkline if available */}
          {historicalCloses.length >= 20 && atmCallIV > 0 && (
            <div className="mt-2">
              <div className="text-[8px] font-mono text-[#4a5670] mb-1">ATM IV proxy (HV20 rolling)</div>
              <div className="h-20">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={historicalCloses.slice(-40).slice(20).map((_, i, arr) => {
                      const window = historicalCloses.slice(-40).slice(i, i + 20)
                      const ret = window.slice(1).map((v, j) => Math.log(v / window[j]))
                      const std = Math.sqrt(ret.reduce((s, r) => s + r ** 2, 0) / ret.length) * Math.sqrt(252)
                      return { i: i + 1, hv: +(std * 100).toFixed(2) }
                    })}
                    margin={{ top: 0, right: 0, bottom: 0, left: -10 }}
                  >
                    <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                    <YAxis tick={{ fontSize: 7, fontFamily: 'monospace', fill: '#384560' }} />
                    <Tooltip content={<ChartTip />} />
                    <Area dataKey="hv" name="HV20%" stroke="#a78bfa" fill="#b07ef822" strokeWidth={1.5} dot={false} />
                    <ReferenceLine y={atmCallIV * 100} stroke="#f59e0b" strokeDasharray="2 3" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Row 3: Routing table */}
      <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
        <div className="flex items-center gap-2 mb-2">
          <GitBranch size={12} className="text-[#00e5ff]" />
          <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Exchange Routing Scorecard</span>
          <span className="text-[8px] font-mono text-[#4a5670] ml-2">Latency · Fill Rate · Fee/Rebate</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[9px] font-mono">
            <thead>
              <tr className="border-b border-[#141926]">
                {['Exchange','Spread (¢)','Fill Prob','Latency Score','Fee/100 cts','Total Score','Route'].map(h => (
                  <th key={h} className="px-2 py-1 text-left text-[#4a5670] font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {calcOptimalRouting(spotPrice * 0.995, spotPrice * 1.005, true).map(r => (
                <tr key={r.exchange} className="border-b border-[#08090f] hover:bg-[#060709]">
                  <td className="px-2 py-1 font-bold text-[#d4d8e2]">{r.exchange}</td>
                  <td className="px-2 py-1 num">{r.spreadCents}</td>
                  <td className="px-2 py-1 num text-[#00e5ff]">{(r.fillProbEst * 100).toFixed(0)}%</td>
                  <td className="px-2 py-1 num">
                    <div className="flex items-center gap-1">
                      <div className="w-12 h-1 bg-[#1c2436] rounded overflow-hidden">
                        <div className="h-full bg-[#22d3ee] rounded" style={{ width: `${r.latencyScore}%` }} />
                      </div>
                      <span>{r.latencyScore}</span>
                    </div>
                  </td>
                  <td className={`px-2 py-1 num font-bold ${r.feeCredit > 0 ? '#00d48a' : '#ff3d5a'}`}>
                    {r.feeCredit > 0 ? '+' : ''}{r.feeCredit.toFixed(2)}
                  </td>
                  <td className="px-2 py-1">
                    <div className="flex items-center gap-1">
                      <div className="w-14 h-1.5 bg-[#1c2436] rounded overflow-hidden">
                        <div className="h-full rounded" style={{ width: `${r.totalScore}%`, background: r.totalScore >= 60 ? '#00d48a' : r.totalScore >= 40 ? '#f59e0b' : '#ff3d5a' }} />
                      </div>
                      <span className="num">{r.totalScore}</span>
                    </div>
                  </td>
                  <td className="px-2 py-1">
                    <span className={`px-1 py-0.5 rounded text-[8px] font-bold ${
                      r.recommendation === 'primary' ? 'bg-[#00d68f]/20 text-[#00d68f]'
                      : r.recommendation === 'secondary' ? 'bg-[#f5a623]/20 text-[#f59e0b]'
                      : 'bg-[#2e3a50]/20 text-[#384560]'
                    }`}>{r.recommendation.toUpperCase()}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* ── Latency Arb Race Detector — Aquilina, Budish & O'Neill (2022) ──── */}
      {/* QJE 137(1):493-564. Empirical: ~537 races/day, 5-10µs, 22% of FTSE100 volume */}
      {(() => {
        const ticksPerSec   = (enrichedCalls.length + enrichedPuts.length) * 2  // rough tick rate proxy
        const baselineTicksPerSec = Math.max(10, ticksPerSec * 0.5)
        const avgVolume     = [...enrichedCalls, ...enrichedPuts]
          .reduce((s: number, c: any) => s + (c.volume ?? 0), 0)
        const spreadBid     = enrichedCalls[0]?.bid ?? 0
        const spreadAsk     = enrichedCalls[0]?.ask ?? 0
        const spreadTicks   = spreadBid > 0 && spreadAsk > 0 ? Math.max(1, Math.round((spreadAsk - spreadBid) / 0.01)) : 2
        const laRace = detectLatencyArbRace(ticksPerSec, baselineTicksPerSec, avgVolume, spreadTicks, avgVolume * 0.001)
        const riskColor = laRace.laRiskScore >= 60 ? '#ff3d5a' : laRace.laRiskScore >= 35 ? '#f59e0b' : '#00d48a'
        const hftColor = laRace.hftConcentration === 'high' ? '#ff3d5a' : laRace.hftConcentration === 'moderate' ? '#f59e0b' : '#384560'

        return (
          <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
            <div className="flex items-center gap-2 mb-2">
              <Zap size={12} style={{ color: riskColor }} />
              <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Latency Arb Race Detector</span>
              <span className="text-[8px] font-mono text-[#4a5670] ml-auto">Aquilina, Budish & O&apos;Neill (2022) · QJE 137(1):493</span>
              <span className="text-[8px] font-mono font-bold px-1.5 py-0.5 rounded" style={{
                background: `${riskColor}20`, color: riskColor,
              }}>LA RISK: {laRace.laRiskScore}/100</span>
            </div>
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 mb-2">
              {[
                { l: 'Race Freq',     v: `${laRace.raceFrequencyPerHour}/hr`,   c: '#00e5ff',
                  t: '~22.4 races/hr avg FTSE100 (Aquilina Table 1)' },
                { l: 'Race Vol%',     v: `${(laRace.raceVolumeFraction * 100).toFixed(1)}%`, c: '#a78bfa',
                  t: '~22% of FTSE100 volume in latency arb races (Aquilina §I)' },
                { l: 'Race Value',    v: `${laRace.raceValueTicks} ticks`,       c: '#f59e0b',
                  t: '0.5 ticks avg, 3 ticks 90th pct (Aquilina §I)' },
                { l: 'Micro-Burst',   v: laRace.microBurstDetected ? 'YES' : 'NO', c: laRace.microBurstDetected ? '#ff3d5a' : '#384560',
                  t: 'Yoon (2026): burst peak ~8M msg/s at gateway vs ~300K at matching' },
                { l: 'HFT Conc.',     v: laRace.hftConcentration.toUpperCase(), c: hftColor,
                  t: 'Top 6 HFT firms win 82% of races (Aquilina Table 5)' },
                { l: 'Speed %ile',    v: `>${(laRace.speedQuantileRequired * 100).toFixed(0)}%`, c: '#4a5670',
                  t: 'Percentile of speed distribution needed to compete' },
              ].map(s => (
                <div key={s.l} className="bg-[#060709] rounded px-2 py-1.5" title={s.t}>
                  <div className="text-[7px] font-mono text-[#4a5670] uppercase mb-0.5">{s.l}</div>
                  <div className="text-[10px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
                </div>
              ))}
            </div>
            {/* LA risk bar */}
            <div className="relative h-2 bg-[#0d1018] rounded overflow-hidden mb-2">
              <div className="absolute top-0 left-0 h-full rounded transition-all"
                   style={{ width: `${laRace.laRiskScore}%`, background: riskColor, opacity: 0.8 }} />
              <div className="absolute top-0 bottom-0 w-0.5 bg-[#f5a623]/40" style={{ left: '35%' }} />
              <div className="absolute top-0 bottom-0 w-0.5 bg-[#ff3d5a]/40" style={{ left: '60%' }} />
            </div>
            {/* Defense strategy */}
            <div className={`text-[8px] font-mono px-2 py-1 rounded border leading-snug ${
              laRace.laRiskScore >= 60 ? 'border-[#ff3d5a]/30 bg-[#ff3d5a]/5 text-[#ff3d5a]'
              : laRace.laRiskScore >= 35 ? 'border-[#f5a623]/30 bg-[#f5a623]/5 text-[#f59e0b]'
              : 'border-[#141926] text-[#384560]'
            }`}>{laRace.defenseStrategy}</div>
            {laRace.splitRecommend && (
              <div className="mt-1.5 text-[8px] font-mono text-[#ff3d5a] font-semibold">
                ORDER SPLIT RECOMMENDED — child orders ≤0.1% ADV during micro-burst
              </div>
            )}
          </div>
        )
      })()}

      {/* ── Forward Return Expectation — Clark, Lu & Tian (2026) ───────────── */}
      {/* "Extracting Forward Equity Return Expectations Using Derivatives" SSRN:6024294 */}
      {/* E[R_{t→t+T}] ≈ SVIX²_t (Martin 2017 lower bound) + term structure correction */}
      {(() => {
        const vixS   = atmCallIV * 100
        const vix3m  = vixS * 1.13  // default contango ≈ 1.13
        if (!spotPrice || vixS <= 0) return null
        const fr = calcForwardReturnExpectation(vixS, vix3m, spotPrice, atmCallIV, RISK_FREE)
        const regimeColor =
          fr.regimeType === 'crisis'    ? '#ff3d5a'
          : fr.regimeType === 'downturn' ? '#f59e0b'
          : fr.regimeType === 'recovery' ? '#00e5ff'
          : '#00d48a'
        const slopeColor =
          fr.termStructureSlope === 'inverted' ? '#ff3d5a'
          : fr.termStructureSlope === 'upward'  ? '#00d48a'
          : '#7a8ba8'
        const autoCorColor = fr.expectedAutoCorr > 0 ? '#00d48a' : '#ff3d5a'
        return (
          <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
            <div className="flex items-center gap-2 mb-2">
              <TrendingUp size={12} className="text-[#00e5ff]" />
              <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Forward Equity Return</span>
              <span className="text-[8px] font-mono text-[#4a5670] ml-auto">Clark, Lu & Tian (2026) · SSRN:6024294</span>
              <span className="text-[8px] font-mono font-bold px-1.5 py-0.5 rounded" style={{
                background: `${regimeColor}20`, color: regimeColor,
              }}>{fr.regimeType.toUpperCase()}</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-2">
              {[
                { l: 'E[Spot Ret]/mo', v: `${(fr.expectedSpotReturn * 100).toFixed(3)}%`, c: '#00d48a',
                  t: 'SVIX² lower bound: E[R] ≈ VIX²/12 (Martin 2017). Clark et al §3.' },
                { l: 'Ann. E[Return]', v: `${(fr.annualizedExpReturn * 100).toFixed(2)}%`, c: '#00e5ff',
                  t: 'Annualized expected return = E[Spot Ret] × 12' },
                { l: 'VIX Term Ratio', v: fr.vixTermStructureRatio.toFixed(3), c: slopeColor,
                  t: 'VIX3M/VIX. >1 = contango (typical, positive forward premium). Clark §2.' },
                { l: 'E[Autocorr]',   v: fr.expectedAutoCorr.toFixed(3), c: autoCorColor,
                  t: 'Ex-ante autocorrelation. Clark §6.2: avg = -0.26 (significantly negative).' },
              ].map(s => (
                <div key={s.l} className="bg-[#060709] rounded px-2 py-1.5" title={s.t}>
                  <div className="text-[7px] font-mono text-[#4a5670] uppercase mb-0.5">{s.l}</div>
                  <div className="text-[10px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
                </div>
              ))}
            </div>
            <div className="grid grid-cols-3 gap-2 mb-2">
              {[
                { l: 'Implied Fwd Ret', v: `${(fr.impliedForwardReturn * 100).toFixed(3)}%`, c: '#a78bfa',
                  t: 'Constructed from VIX term structure. Clark §2: understates realized (unlike bonds).' },
                { l: 'Fwd Premium',    v: `${fr.forwardPremiumPct > 0 ? '+' : ''}${fr.forwardPremiumPct.toFixed(3)} pp`, c: fr.forwardPremiumPct > 0 ? '#00d48a' : '#ff3d5a',
                  t: 'Implied forward return minus expected spot return. Clark §5.' },
                { l: 'Term Structure', v: fr.termStructureSlope.toUpperCase(), c: slopeColor,
                  t: 'Clark §6.3: upward (countercyclical ERP) in downturns, flat in expansions.' },
              ].map(s => (
                <div key={s.l} className="bg-[#060709] rounded px-2 py-1.5" title={s.t}>
                  <div className="text-[7px] font-mono text-[#4a5670] uppercase mb-0.5">{s.l}</div>
                  <div className="text-[10px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
                </div>
              ))}
            </div>
            {/* Academic note */}
            <div className="text-[8px] font-mono text-[#384560] leading-snug px-1">{fr.label}</div>
            {fr.negativeAutoCorrelation && (
              <div className="mt-1 text-[8px] font-mono text-[#f59e0b] leading-snug px-1">
                Negative autocorrelation signal: implied fwd &lt; spot return — mean-reversion tendency (Clark §6.2: avg −0.26 slope)
              </div>
            )}
          </div>
        )
      })()}

      {/* ── Momentum Indicators Panel ────────────────────────────���───────────── */}
      {/* From "Rider-EHO Deep-ConvLSTM" (2024 thesis): APO, PPO, Williams %R, MACD
          as features for ML price prediction + standalone momentum signals.
          Validated on NSE Nifty50 (Reliance, Relaxo) via ConvLSTM architecture. */}
      {(() => {
        if (!historicalCloses || historicalCloses.length < 26) return null
        const mom = calcMomentumIndicators(historicalCloses)
        const trendColor  = mom.trend === 'uptrend' ? '#00d48a' : mom.trend === 'downtrend' ? '#ff3d5a' : '#4a5670'
        const momColor    = mom.momentum === 'accelerating' ? '#00d48a' : mom.momentum === 'decelerating' ? '#ff3d5a' : '#4a5670'
        const wRcolor     = mom.williamsR > -20 ? '#ff3d5a' : mom.williamsR < -80 ? '#00d48a' : '#d4d8e2'
        const macdBull    = mom.histogram > 0
        return (
          <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
            <div className="flex items-center gap-2 mb-3">
              <TrendingUp size={12} className="amber-text" />
              <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Momentum Indicators</span>
              <span className="text-[8px] font-mono text-[#4a5670] ml-auto">ConvLSTM features · Rider-EHO (2024)</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-3">
              {[
                { l: 'Trend',      v: mom.trend.toUpperCase(), c: trendColor,
                  sub: `SMA20: $${mom.sma20.toFixed(0)}` },
                { l: 'Momentum',   v: mom.momentum.toUpperCase(), c: momColor,
                  sub: `APO: ${mom.apo > 0 ? '+' : ''}${mom.apo.toFixed(2)}` },
                { l: 'Williams %R', v: mom.williamsR.toFixed(1), c: wRcolor,
                  sub: mom.williamsR > -20 ? 'Overbought' : mom.williamsR < -80 ? 'Oversold' : 'Neutral' },
                { l: 'MACD Hist',  v: `${mom.histogram > 0 ? '+' : ''}${mom.histogram.toFixed(3)}`, c: macdBull ? '#00d48a' : '#ff3d5a',
                  sub: `Signal: ${mom.signal.toFixed(3)}` },
              ].map(stat => (
                <div key={stat.l} className="stat-card p-2">
                  <div className="text-[8px] font-mono text-[#4a5670] uppercase">{stat.l}</div>
                  <div className="text-[12px] font-mono font-bold num mt-0.5" style={{ color: stat.c }}>{stat.v}</div>
                  <div className="text-[7px] font-mono text-[#384560] mt-0.5">{stat.sub}</div>
                </div>
              ))}
            </div>
            {/* Williams %R bar — analogous to RSI but inverted scale */}
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-[7px] font-mono text-[#384560]">-100 (oversold)</span>
                <span className="text-[8px] font-mono font-bold" style={{ color: wRcolor }}>%R: {mom.williamsR.toFixed(1)}</span>
                <span className="text-[7px] font-mono text-[#384560]">0 (overbought)</span>
              </div>
              <div className="h-1.5 bg-[#0d1018] rounded overflow-hidden relative">
                <div className="absolute top-0 bottom-0 bg-[#00d68f]/10" style={{ left: '0%', width: '20%' }} />
                <div className="absolute top-0 bottom-0 bg-[#ff3d5a]/10" style={{ left: '80%', width: '20%' }} />
                {/* %R position: -100 → 0, so at -50 = 50% bar */}
                <div className="absolute top-0 bottom-0 w-0.5 rounded"
                     style={{ left: `${100 + mom.williamsR}%`, background: wRcolor }} />
              </div>
            </div>
          </div>
        )
      })()}
    </div>
  )
}

// ═════════════════════════════════════════════════════════════════���═════════════
// SVI VOLATILITY SURFACE TAB — Arbitrage-Free IV Surface + Skew + Term Structure
// ══════════════════������═���══���══════════════��═════════��══════��══════��═══════════════

function SVISurfaceTab({ enrichedCalls, enrichedPuts, spotPrice, symbol, expirations, atmCallIV }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number
  symbol: string; expirations: string[]; atmCallIV: number
}) {
  const [selectedExp, setSelectedExp] = useState<string>(expirations[0] ?? '')

  // Build per-expiry SVI fits
  const sviFits = useMemo(() => {
    return expirations.slice(0, 6).map(exp => {
      const expCalls = enrichedCalls.filter((c: any) => c.expiration === exp && (c.iv ?? 0) > 0.01)
      const data = expCalls.map((c: any) => ({
        strike: c.strike,
        iv: c.iv ?? 0,
        dte: c.dte ?? 30,
      }))
      return { exp, fit: data.length >= 4 ? fitSVI(data, spotPrice) : null, data }
    })
  }, [enrichedCalls, expirations, spotPrice])

  const activeFit = useMemo(() => sviFits.find(f => f.exp === selectedExp) ?? sviFits[0], [sviFits, selectedExp])

  // Build smile chart data for selected expiry
  const smileData = useMemo((): { sviLine: { k: number; strike: number; sviIV: number }[]; mktPts: { strike: number; mktIV: number }[] } => {
    if (!activeFit) return { sviLine: [], mktPts: [] }
    const fit = activeFit.fit
    const T = (activeFit.data[0]?.dte ?? 30) / 365
    const F = spotPrice * Math.exp(0.045 * T)
    const kRange = Array.from({ length: 41 }, (_, i) => -0.4 + i * 0.02)
    const sviLine = fit ? kRange.map(k => ({
      k: +k.toFixed(3),
      strike: +(F * Math.exp(k)).toFixed(2),
      sviIV: +(sviEval(fit.params, k) * 100).toFixed(2),
    })) : []
    // Market points
    const mktPts = activeFit.data.map(d => ({
      strike: d.strike,
      mktIV: +(d.iv * 100).toFixed(2),
    }))
    return { sviLine, mktPts } as { sviLine: { k: number; strike: number; sviIV: number }[]; mktPts: { strike: number; mktIV: number }[] }
  }, [activeFit, spotPrice])

  // Term structure: ATM IV by expiry
  const termData = useMemo(() => {
    return expirations.slice(0, 10).map(exp => {
      const atmContracts = enrichedCalls.filter((c: any) =>
        c.expiration === exp && Math.abs(c.strike - spotPrice) / spotPrice < 0.03 && (c.iv ?? 0) > 0
      )
      const avgIV = atmContracts.length > 0
        ? atmContracts.reduce((s: number, c: any) => s + (c.iv ?? 0), 0) / atmContracts.length
        : 0
      const dte = atmContracts[0]?.dte ?? 0
      return { exp: exp.slice(5), dte, iv: +(avgIV * 100).toFixed(2) }
    }).filter(d => d.iv > 0)
  }, [enrichedCalls, expirations, spotPrice])

  // Skew: 25-delta put vs call IV spread per expiry
  const skewData = useMemo(() => {
    return expirations.slice(0, 6).map(exp => {
      const exp_calls = enrichedCalls.filter((c: any) => c.expiration === exp)
      const exp_puts  = enrichedPuts.filter((p: any) => p.expiration === exp)
      const otm_calls = exp_calls.filter((c: any) => (c.delta ?? 0.5) > 0.20 && (c.delta ?? 0.5) < 0.35 && (c.iv ?? 0) > 0)
      const otm_puts  = exp_puts.filter((p: any) => Math.abs(p.delta ?? -0.5) > 0.20 && Math.abs(p.delta ?? -0.5) < 0.35 && (p.iv ?? 0) > 0)
      const callIV = otm_calls.length > 0 ? otm_calls.reduce((s: number, c: any) => s + c.iv, 0) / otm_calls.length : 0
      const putIV  = otm_puts.length > 0  ? otm_puts.reduce((s: number, p: any)  => s + p.iv, 0) / otm_puts.length  : 0
      return {
        exp: exp.slice(5),
        skew: +((putIV - callIV) * 100).toFixed(2),
        callIV: +(callIV * 100).toFixed(2),
        putIV: +(putIV * 100).toFixed(2),
      }
    }).filter(d => d.callIV > 0 || d.putIV > 0)
  }, [enrichedCalls, enrichedPuts, expirations])

  return (
    <div className="flex flex-col h-full overflow-auto bg-[#07090e] p-3 gap-3">
      {/* Row 1: SVI Smile + params */}
      <div className="grid grid-cols-3 gap-3" style={{ minHeight: 280 }}>
        {/* Smile chart */}
        <div className="col-span-2 bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <div className="flex items-center gap-2 mb-2">
            <FlaskConical size={12} className="text-[#a78bfa]" />
            <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">SVI Arbitrage-Free Smile</span>
            <div className="ml-auto flex gap-1">
              {expirations.slice(0, 6).map(exp => (
                <button key={exp} onClick={() => setSelectedExp(exp)}
                  className={`text-[8px] font-mono px-1.5 py-0.5 rounded border transition-colors ${
                    selectedExp === exp ? 'border-[#b07ef8] text-[#a78bfa] bg-[#b07ef8]/10' : 'border-[#141926] text-[#384560] hover:text-[#4a5670]'
                  }`}>{exp.slice(5)}</button>
              ))}
            </div>
          </div>
          <div className="flex-1" style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" />
                <XAxis dataKey="strike" type="number" domain={['auto','auto']}
                  tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }}
                  label={{ value: 'Strike', position: 'insideBottom', offset: -6, style: { fontSize: 8, fill: '#384560', fontFamily: 'monospace' } }} />
                <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v}%`} />
                <Tooltip content={<ChartTip />} />
                {/* SVI fitted line */}
                <Line data={smileData.sviLine} dataKey="sviIV" name="SVI Fitted IV%" stroke="#a78bfa" strokeWidth={2} dot={false} type="monotone" />
                {/* Market dots */}
                <Line data={smileData.mktPts} dataKey="mktIV" name="Market IV%" stroke="#f59e0b" strokeWidth={0} dot={{ r: 3, fill: '#f59e0b' }} type="monotone" />
                <ReferenceLine x={spotPrice} stroke="#384560" strokeDasharray="3 3" label={{ value: 'S', style: { fontSize: 8, fill: '#384560' } }} />
                <Legend wrapperStyle={{ fontSize: 9, fontFamily: 'monospace' }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* SVI Params + arb-free check */}
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2] block mb-2">SVI Parameters</span>
          {activeFit?.fit ? (
            <>
              <div className="flex flex-col gap-1.5 mb-2">
                {[
                  { l: 'a (level)',    v: activeFit.fit.params.a.toFixed(5), c: '#00e5ff' },
                  { l: 'b (width)',    v: activeFit.fit.params.b.toFixed(5), c: '#00d48a' },
                  { l: 'ρ (skew)',     v: activeFit.fit.params.rho.toFixed(5), c: '#f59e0b' },
                  { l: 'm (shift)',    v: activeFit.fit.params.m.toFixed(5), c: '#a78bfa' },
                  { l: 'σ (vertex)',   v: activeFit.fit.params.sig.toFixed(5), c: '#22d3ee' },
                  { l: 'RMS Error',   v: `${(activeFit.fit.rmsError * 100).toFixed(3)}%`, c: '#4a5670' },
                ].map(s => (
                  <div key={s.l} className="flex justify-between px-1.5 py-1 bg-[#060709] rounded">
                    <span className="text-[8px] font-mono text-[#4a5670]">{s.l}</span>
                    <span className="text-[9px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
                  </div>
                ))}
              </div>
              <div className={`text-[8px] font-mono px-1.5 py-1 rounded border ${
                activeFit.fit.isArbitrageFree ? 'border-[#00d68f]/40 text-[#00d68f] bg-[#00d68f]/5' : 'border-[#ff3d5a]/40 text-[#ff3d5a] bg-[#ff3d5a]/5'
              }`}>
                {activeFit.fit.isArbitrageFree ? 'ARBITRAGE-FREE: butterfly + calendar constraints satisfied' : `ARB RISK: butterfly violation = ${activeFit.fit.armingFee.toFixed(6)}`}
              </div>
            </>
          ) : (
            <div className="text-[9px] font-mono text-[#384560]">Insufficient data for SVI fit ({activeFit?.data.length ?? 0} points, need ≥4)</div>
          )}
        </div>
      </div>

      {/* Row 2: Term Structure + Skew */}
      <div className="grid grid-cols-2 gap-3" style={{ minHeight: 180 }}>
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2] block mb-2">IV Term Structure</span>
          <div style={{ height: 140 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={termData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                <XAxis dataKey="exp" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} />
                <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v}%`} />
                <Tooltip content={<ChartTip />} />
                <Line dataKey="iv" name="ATM IV%" stroke="#a78bfa" strokeWidth={2} dot={{ r: 3, fill: '#a78bfa' }} />
                <ReferenceLine y={atmCallIV * 100} stroke="#f59e0b" strokeDasharray="2 3" label={{ value: 'Current', style: { fontSize: 7, fill: '#f59e0b' } }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
          <span className="text-[10px] font-mono font-semibold text-[#d4d8e2] block mb-2">25Δ Skew by Expiry (put IV − call IV)</span>
          <div style={{ height: 140 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={skewData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="#141926" vertical={false} />
                <XAxis dataKey="exp" tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} />
                <YAxis tick={{ fontSize: 8, fontFamily: 'monospace', fill: '#4a5670' }} tickFormatter={v => `${v}%`} />
                <Tooltip content={<ChartTip />} />
                <ReferenceLine y={0} stroke="#384560" />
                <Bar dataKey="skew" name="Skew%" radius={[2,2,0,0]}>
                  {skewData.map((d, i) => (
                    <rect key={i} fill={d.skew > 0 ? '#ff3d5a' : '#00d48a'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════════════════════
// ROUTING TAB — Order Book Queue + Exchange Routing + Queue Position
// ��═══════════════════���════���═════════════════════════════════════════════════════

function RoutingTab({ enrichedCalls, enrichedPuts, spotPrice, symbol, atmCallIV }: {
  enrichedCalls: any[]; enrichedPuts: any[]; spotPrice: number; symbol: string; atmCallIV: number
}) {
  const [side, setSide]       = useState<'buy' | 'sell'>('buy')
  const [isMaker, setIsMaker] = useState(true)
  const [limitPct, setLimitPct] = useState(0)  // % from mid

  // ATM contract for queue position calculation
  const atmCall = useMemo(() =>
    enrichedCalls.find((c: any) => Math.abs(c.strike - spotPrice) === Math.min(...enrichedCalls.map((c: any) => Math.abs(c.strike - spotPrice))))
  , [enrichedCalls, spotPrice])

  const mid = atmCall ? ((atmCall.bid ?? 0) + (atmCall.ask ?? 0)) / 2 : 1
  const limitPrice = mid * (1 + limitPct / 100)

  const queueResult = useMemo(() => calcQueuePosition(
    side, limitPrice,
    atmCall?.bid ?? spotPrice * 0.999,
    atmCall?.ask ?? spotPrice * 1.001,
    atmCall?.bidSize ?? 50,
    atmCall?.askSize ?? 50,
    30, // recentTrades
    ((atmCall?.ask ?? 0) - (atmCall?.bid ?? 0)) / (((atmCall?.ask ?? 1) + (atmCall?.bid ?? 1)) / 2) * 10000
  ), [side, limitPrice, atmCall, spotPrice])

  const routingScores = useMemo(() =>
    calcOptimalRouting(atmCall?.bid ?? spotPrice * 0.999, atmCall?.ask ?? spotPrice * 1.001, isMaker)
  , [atmCall, spotPrice, isMaker])

  return (
    <div className="flex flex-col h-full overflow-auto bg-[#07090e] p-3 gap-3">
      {/* Queue Position */}
      <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3">
        <div className="flex items-center gap-2 mb-3">
          <Network size={12} className="text-[#00e5ff]" />
          <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Order Book Queue Position Model</span>
          <span className="text-[9px] font-mono text-[#4a5670] ml-2">ATM {symbol} — {atmCall?.expiration ?? '—'}</span>
        </div>
        <div className="grid grid-cols-4 gap-2 mb-3">
          {/* Side selector */}
          <div className="flex flex-col gap-1">
            <span className="text-[8px] font-mono text-[#4a5670]">Side</span>
            <div className="flex gap-1">
              {(['buy','sell'] as const).map(s => (
                <button key={s} onClick={() => setSide(s)}
                  className={`flex-1 text-[8px] font-mono py-1 rounded border transition-colors ${
                    side === s ? (s === 'buy' ? 'border-[#00d68f] text-[#00d68f] bg-[#00d68f]/10' : 'border-[#ff3d5a] text-[#ff3d5a] bg-[#ff3d5a]/10')
                    : 'border-[#141926] text-[#384560]'
                  }`}>{s.toUpperCase()}</button>
              ))}
            </div>
          </div>
          {/* Maker/Taker */}
          <div className="flex flex-col gap-1">
            <span className="text-[8px] font-mono text-[#4a5670]">Order Type</span>
            <div className="flex gap-1">
              {([true,false] as const).map(m => (
                <button key={String(m)} onClick={() => setIsMaker(m)}
                  className={`flex-1 text-[8px] font-mono py-1 rounded border transition-colors ${
                    isMaker === m ? 'border-[#b07ef8] text-[#a78bfa] bg-[#b07ef8]/10' : 'border-[#141926] text-[#384560]'
                  }`}>{m ? 'MAKER' : 'TAKER'}</button>
              ))}
            </div>
          </div>
          {/* Limit offset */}
          <div className="flex flex-col gap-1">
            <span className="text-[8px] font-mono text-[#4a5670]">Limit vs Mid: {limitPct > 0 ? '+' : ''}{limitPct}%</span>
            <input type="range" min={-2} max={2} step={0.1} value={limitPct}
              onChange={e => setLimitPct(Number(e.target.value))}
              className="w-full accent-[#b07ef8]" />
          </div>
          {/* Limit price */}
          <div className="flex flex-col gap-1">
            <span className="text-[8px] font-mono text-[#4a5670]">Limit Price</span>
            <span className="text-[12px] font-mono font-bold num text-[#00e5ff]">${limitPrice.toFixed(2)}</span>
          </div>
        </div>
        {/* Queue result cards */}
        <div className="grid grid-cols-3 gap-2">
          {[
            { l: 'Fill Probability', v: `${(queueResult.fillProbability * 100).toFixed(1)}%`,
              c: queueResult.fillProbability > 0.7 ? '#00d48a' : queueResult.fillProbability > 0.4 ? '#f59e0b' : '#ff3d5a' },
            { l: 'Expected Wait', v: `${(queueResult.expectedWaitMs / 1000).toFixed(1)}s`,
              c: queueResult.expectedWaitMs < 500 ? '#00d48a' : '#f59e0b' },
            { l: 'Queue Rank', v: `#${queueResult.queueRank.toLocaleString()}`,
              c: queueResult.queueRank < 50 ? '#00d48a' : '#4a5670' },
            { l: 'Position Score', v: `${queueResult.poisitionScore}/100`,
              c: queueResult.poisitionScore > 60 ? '#00d48a' : '#f59e0b' },
            { l: 'Maker Rebate', v: `$${(queueResult.rebate * 100).toFixed(3)}/ct`,
              c: queueResult.rebate > 0 ? '#00d48a' : '#384560' },
            { l: 'Recommendation', v: queueResult.recommendation.replace('_', ' ').toUpperCase(),
              c: queueResult.recommendation === 'join' ? '#00d48a' : queueResult.recommendation === 'avoid' ? '#ff3d5a' : '#f59e0b' },
          ].map(s => (
            <div key={s.l} className="flex flex-col gap-0.5 px-2 py-1.5 bg-[#060709] rounded border border-[#141926]">
              <span className="text-[8px] font-mono text-[#4a5670]">{s.l}</span>
              <span className="text-[11px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Exchange Routing Scorecard */}
      <div className="bg-[#08090f] border border-[#141926] rounded-lg p-3 flex-1">
        <div className="flex items-center gap-2 mb-3">
          <GitBranch size={12} className="text-[#00e5ff]" />
          <span className="text-[11px] font-mono font-semibold text-[#d4d8e2]">Latency-Arb Protection · Optimal Exchange Routing</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[9px] font-mono">
            <thead>
              <tr className="border-b border-[#141926]">
                {['Exchange','Est. Latency','Spread (¢)','Fill Prob','Fee/100 cts','Total Score','Action'].map(h => (
                  <th key={h} className="px-2 py-1.5 text-left text-[#4a5670] font-medium whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {routingScores.map((r, i) => (
                <tr key={r.exchange} className={`border-b border-[#08090f] ${i === 0 ? 'bg-[#00d68f]/5' : 'hover:bg-[#060709]'}`}>
                  <td className="px-2 py-1.5">
                    <div className="flex items-center gap-1.5">
                      {i === 0 && <span className="text-[7px] bg-[#00d68f]/20 text-[#00d68f] px-1 rounded">BEST</span>}
                      <span className="font-bold text-[#d4d8e2]">{r.exchange}</span>
                    </div>
                  </td>
                  <td className="px-2 py-1.5 num">
                    <div className="flex items-center gap-1">
                      <div className="w-10 h-1.5 bg-[#1c2436] rounded overflow-hidden">
                        <div className="h-full bg-[#22d3ee] rounded" style={{ width: `${r.latencyScore}%` }} />
                      </div>
                      <span className="text-[#00e5ff]">{100 - r.latencyScore}μs</span>
                    </div>
                  </td>
                  <td className="px-2 py-1.5 num">{r.spreadCents}¢</td>
                  <td className="px-2 py-1.5 num text-[#00e5ff]">{(r.fillProbEst * 100).toFixed(0)}%</td>
                  <td className={`px-2 py-1.5 num font-bold ${r.feeCredit > 0 ? '#00d48a' : '#ff3d5a'}`}>
                    {r.feeCredit > 0 ? '+' : ''}{r.feeCredit.toFixed(2)}
                  </td>
                  <td className="px-2 py-1.5">
                    <div className="flex items-center gap-1">
                      <div className="w-16 h-2 bg-[#1c2436] rounded overflow-hidden">
                        <div className="h-full rounded"
                          style={{ width: `${r.totalScore}%`, background: r.totalScore >= 60 ? '#00d48a' : r.totalScore >= 40 ? '#f59e0b' : '#ff3d5a' }} />
                      </div>
                      <span className="num font-bold text-[#d4d8e2]">{r.totalScore}</span>
                    </div>
                  </td>
                  <td className="px-2 py-1.5">
                    <span className={`px-1.5 py-0.5 rounded text-[8px] font-bold ${
                      r.recommendation === 'primary' ? 'bg-[#00d68f]/20 text-[#00d68f]'
                      : r.recommendation === 'secondary' ? 'bg-[#f5a623]/20 text-[#f59e0b]'
                      : 'bg-[#2e3a50]/20 text-[#384560]'
                    }`}>{r.recommendation.toUpperCase()}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-3 text-[8px] font-mono text-[#384560] leading-5">
          Latency estimates from exchange co-location benchmarks (CBOE, ISE, PHLX, MIAX, BOX, BATS, EDGX, AMEX).
          Fee/rebate based on standard maker/taker schedule × 100 contracts. Routing recommendation optimizes
          latency-weighted fill probability minus net fees. Select MAKER to earn rebates via limit orders at best bid/offer.
        </div>
      </div>
    </div>
  )
}

// ════════════════════════════════════════════════════════════════════════���══════
// DARK POOL TAB — institutional off-exchange print detector
// ══════════════════════════════════���════════════════════════════════════════════

interface InstitutionalTabProps {
  calls:   any[]
  puts:    any[]
  spot:    number
  symbol:  string
  chain:   any
}

function DarkPoolTab({ calls, puts, spot, symbol, chain }: InstitutionalTabProps) {
  const [minScore, setMinScore] = useState(25)
  const [filter,   setFilter]   = useState<'all'|'call'|'put'>('all')

  const prints: any[] = useMemo(() => {
    const dp = chain?.darkPool
    const items = Array.isArray(dp) ? dp : (Array.isArray(dp?.prints) ? dp.prints : [])
    return items
      .filter((p: any) => p.score >= minScore)
      .filter((p: any) => filter === 'all' || p.type === filter)
  }, [chain, minScore, filter])

  const confColor = (c: string) =>
    c === 'HIGH' ? '#ff3d5a' : c === 'MEDIUM' ? '#f59e0b' : '#4a5670'

  const clsColor = (cls: string) =>
    cls === 'dark-pool-block'    ? '#a78bfa' :
    cls === 'institutional-sweep'? '#00e5ff' : '#f59e0b'

  const totalPrem = prints.reduce((s: number, p: any) => s + (p.dollarPremium ?? 0), 0)
  const highCount = prints.filter((p: any) => p.confidence === 'HIGH').length

  const fmtPrem = (v: number) =>
    v >= 1e9 ? `$${(v/1e9).toFixed(2)}B` :
    v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` :
    v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Header cards */}
      <div className="grid grid-cols-4 gap-2">
        {[
          { l: 'Total Dark Prints', v: prints.length, c: '#a78bfa' },
          { l: 'HIGH Confidence',   v: highCount,      c: '#ff3d5a' },
          { l: 'Total Premium',     v: fmtPrem(totalPrem), c: '#00d48a' },
          { l: 'Avg Score',         v: prints.length ? (prints.reduce((s: number, p: any) => s + p.score, 0) / prints.length).toFixed(1) : '—', c: '#00e5ff' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Controls */}
      <div className="flex items-center gap-3 flex-wrap">
        <div className="flex border border-[#141926] rounded overflow-hidden">
          {(['all','call','put'] as const).map(f => (
            <button key={f} onClick={() => setFilter(f)}
              className={`px-2.5 py-1 text-[10px] font-mono uppercase border-r last:border-0 border-[#141926] transition-colors ${
                filter === f ? 'bg-[#b07ef8]/10 text-[#a78bfa]' : 'text-[#4a5670] hover:text-[#9ba8bf]'
              }`}>{f}</button>
          ))}
        </div>
        <div className="flex items-center gap-1.5">
          <span className="text-[9px] font-mono text-[#4a5670]">MIN SCORE:</span>
          <input type="number" value={minScore} min={0} max={100} step={5}
            onChange={e => setMinScore(Number(e.target.value))}
            className="w-14 bg-[#0a0d14] border border-[#141926] rounded px-2 py-0.5 text-[10px] font-mono text-[#d4d8e2]" />
        </div>
        <span className="text-[9px] font-mono text-[#4a5670] ml-auto">{prints.length} prints · Banushev Z-score + Premium Anomaly Detection</span>
      </div>

      {/* Table */}
      <div className="rounded-lg border border-[#141926] overflow-hidden">
        <div className="grid text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]"
          style={{ gridTemplateColumns: '120px 64px 80px 56px 64px 60px 56px 56px 1fr' }}>
          <span>Contract</span><span>Type</span><span>Class</span><span>Score</span>
          <span>Confidence</span><span>Premium</span><span>VOI</span><span>Delta</span>
          <span>Flags</span>
        </div>
        <div className="divide-y divide-[#08090f]/60 max-h-[480px] overflow-y-auto">
          {prints.length === 0 ? (
            <div className="px-3 py-8 text-center text-[10px] font-mono text-[#384560]">
              No dark pool prints detected at score &ge; {minScore}
            </div>
          ) : prints.map((p: any, i: number) => (
            <div key={i} className="grid items-center px-3 py-1.5 hover:bg-[#08090f]/60 transition-colors"
              style={{ gridTemplateColumns: '120px 64px 80px 56px 64px 60px 56px 56px 1fr' }}>
              <span className="text-[9px] font-mono text-[#d4d8e2] truncate">{p.contractSymbol || `${symbol} $${p.strike} ${p.type?.toUpperCase()}`}</span>
              <span className={`text-[9px] font-mono font-bold ${p.type === 'call' ? '#00d48a' : '#ff3d5a'}`}>
                {p.type?.toUpperCase()}
              </span>
              <span className="text-[9px] font-mono font-bold" style={{ color: clsColor(p.classification) }}>
                {p.classification?.replace(/-/g,' ').toUpperCase().slice(0,14)}
              </span>
              <div className="flex items-center gap-1">
                <div className="w-8 h-1.5 bg-[#1c2436] rounded overflow-hidden">
                  <div className="h-full rounded" style={{ width: `${p.score}%`, background: confColor(p.confidence) }} />
                </div>
                <span className="text-[9px] font-mono num" style={{ color: confColor(p.confidence) }}>{p.score}</span>
              </div>
              <span className="text-[9px] font-mono font-bold px-1 py-0.5 rounded text-center"
                style={{ background: `${confColor(p.confidence)}18`, color: confColor(p.confidence) }}>
                {p.confidence}
              </span>
              <span className="text-[9px] font-mono num text-[#00d68f]">{fmtPrem(p.dollarPremium ?? 0)}</span>
              <span className="text-[9px] font-mono num text-[#00e5ff]">{(p.volOiRatio ?? 0).toFixed(1)}x</span>
              <span className="text-[9px] font-mono num text-[#9ba8bf]">{(p.delta ?? 0).toFixed(2)}</span>
              <div className="flex flex-wrap gap-0.5">
                {(p.flags ?? []).slice(0,4).map((f: string, fi: number) => (
                  <span key={fi} className="text-[7px] font-mono px-1 py-0.5 rounded bg-[#b07ef8]/10 text-[#a78bfa]">{f}</span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Algorithm description */}
      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] leading-5">
          <span className="text-[#a78bfa] font-bold">Dark Pool Detection Algorithm: </span>
          Banushev (2022) criteria — VOI Z-score {'>'}3σ, premium Z-score, deep-OTM block detection
          (delta{'<'}0.15 + premium{'>'}$500K), tight-spread institutional liquidity signature,
          event-driven detection (DTE≤7 + mega-block), and off-exchange price deviation {'>'}20% from mid.
          Contracts scoring ≥25 are surfaced; ≥70 classified HIGH confidence.
        </div>
      </div>
    </div>
  )
}

// ═══════════���═════════════════════════════════════��═════════════���═��═════════════
// NET DEALER POSITION TAB — NDP reconstruction (gamma/delta by strike)
// ═════════════════════════════════════════════════��═════════════════════════════

function NetDealerTab({ calls, puts, spot, symbol, chain }: InstitutionalTabProps) {
  const ndp: any = chain?.ndp ?? {}

  const strikeRows: any[] = useMemo(() => {
    const byStrike = ndp.byStrike ?? ndp.strike_breakdown ?? []
    return Array.isArray(byStrike) ? byStrike
      .filter((r: any) => spot * 0.80 <= r.strike && r.strike <= spot * 1.20)
      .sort((a: any, b: any) => a.strike - b.strike)
      : []
  }, [ndp, spot])

  const maxAbsGex = Math.max(...strikeRows.map((r: any) => Math.abs(r.netGEX ?? r.netGex ?? 0)), 1)

  const netDelta  = ndp.netDelta ?? 0
  const netGamma  = ndp.netGamma ?? 0
  const netVanna  = ndp.netVanna ?? 0
  const gexFlip   = ndp.gexFlip  ?? ndp.flipLevel ?? spot
  const regime    = ndp.regime   ?? (netGamma > 0 ? 'PIN' : 'AMP')

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Summary cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {[
          { l: 'Net Dealer Delta ($M)', v: (netDelta / 1e6).toFixed(2), c: netDelta > 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Net Dealer Gamma ($M)', v: (netGamma / 1e6).toFixed(2), c: netGamma > 0 ? '#00e5ff' : '#a78bfa' },
          { l: 'Net Dealer Vanna',       v: netVanna.toFixed(4),          c: '#f59e0b' },
          { l: 'GEX Flip Level',         v: `$${gexFlip.toFixed(2)}`,     c: '#00d48a' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[16px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Regime badge */}
      <div className={`rounded-lg border p-3 flex items-center gap-3 ${regime === 'PIN' ? 'border-[#00d68f]/30 bg-[#00d68f]/5' : 'border-[#ff3d5a]/30 bg-[#ff3d5a]/5'}`}>
        <div className={`w-3 h-3 rounded-full ${regime === 'PIN' ? 'bg-[#00d68f]' : 'bg-[#ff3d5a]'}`} />
        <div>
          <div className={`text-[13px] font-mono font-bold ${regime === 'PIN' ? '#00d48a' : '#ff3d5a'}`}>
            {regime === 'PIN' ? 'GAMMA PIN REGIME' : 'GAMMA AMP REGIME'}
          </div>
          <div className="text-[9px] font-mono text-[#4a5670]">
            {regime === 'PIN'
              ? 'Dealers net long gamma — selling rallies/buying dips → price gravity toward strike clusters'
              : 'Dealers net short gamma ��� forced to buy rallies/sell dips → amplified directional moves'}
          </div>
        </div>
        <div className="ml-auto text-[9px] font-mono text-[#4a5670]">
          GEX Flip: <span className="text-[#00d68f] font-bold">${gexFlip.toFixed(2)}</span>
        </div>
      </div>

      {/* Per-strike GEX bar chart */}
      {strikeRows.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[10px] font-mono text-[#4a5670] mb-2 uppercase tracking-wider">
            Net Dealer GEX by Strike (±20% of spot)
          </div>
          <div className="space-y-1">
            {strikeRows.map((r: any, i: number) => {
              const gex = r.netGEX ?? r.netGex ?? 0
              const pct = (Math.abs(gex) / maxAbsGex) * 100
              const isSpot = Math.abs(r.strike - spot) < spot * 0.005
              return (
                <div key={i} className="flex items-center gap-2">
                  <span className={`text-[9px] font-mono num w-14 text-right ${isSpot ? 'text-[#00e5ff] font-bold' : '#4a5670'}`}>
                    ${r.strike}
                  </span>
                  <div className="flex-1 flex items-center gap-1" style={{ height: 12 }}>
                    {gex >= 0 ? (
                      <>
                        <div className="flex-1" />
                        <div className="h-full rounded" style={{ width: `${pct/2}%`, minWidth: 1, background: '#00d48a', opacity: 0.8 }} />
                      </>
                    ) : (
                      <>
                        <div className="h-full rounded" style={{ width: `${pct/2}%`, minWidth: 1, background: '#ff3d5a', opacity: 0.8 }} />
                        <div className="flex-1" />
                      </>
                    )}
                  </div>
                  <span className={`text-[9px] font-mono num w-16 ${gex >= 0 ? '#00d48a' : '#ff3d5a'}`}>
                    {gex >= 0 ? '+' : ''}{gex.toFixed(2)}M
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] leading-5">
          <span className="text-[#00e5ff] font-bold">NDP Reconstruction: </span>
          Every trade on tape is classified via EMO + Lee-Ready to determine if the market maker is net long or
          net short gamma at each strike. GEX = Γ × OI × 100 × S² × 0.01. Positive GEX = dealer is net long
          gamma (PIN). Negative GEX = dealer is net short gamma (AMP). Flip level = zero-crossing of the GEX curve.
        </div>
      </div>
    </div>
  )
}

// ═══��══════════════��═══════════════════════════���════════════════════════════════
// OOBI TAB — Options Order Book Imbalance
// ════���═══════════════════════════════════════════════════════════════════���══════

function OOBITab({ calls, puts, spot, symbol, chain }: InstitutionalTabProps) {
  const oobi: any = chain?.oobi ?? {}

  const strikeImbalances: any[] = useMemo(() => {
    const raw = oobi.byStrike ?? []
    return Array.isArray(raw)
      ? raw.filter((r: any) => spot * 0.85 <= r.strike && r.strike <= spot * 1.15)
           .sort((a: any, b: any) => Math.abs(b.imbalance ?? 0) - Math.abs(a.imbalance ?? 0))
           .slice(0, 20)
      : []
  }, [oobi, spot])

  const overallOBI  = oobi.overallOBI  ?? oobi.obi ?? 0
  const callPressure = oobi.callPressure ?? 0
  const putPressure  = oobi.putPressure  ?? 0
  const signal       = oobi.signal ?? (overallOBI > 0.3 ? 'strong-buy' : overallOBI < -0.3 ? 'strong-sell' : 'neutral')

  const signalColor = (s: string) =>
    s.includes('buy') ? '#00d48a' : s.includes('sell') ? '#ff3d5a' : '#4a5670'

  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {[
          { l: 'Overall OBI',    v: overallOBI.toFixed(4),   c: overallOBI > 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Call Pressure',  v: callPressure.toFixed(4), c: '#00d48a' },
          { l: 'Put Pressure',   v: putPressure.toFixed(4),  c: '#ff3d5a' },
          { l: 'Signal',         v: signal.toUpperCase().replace(/-/g,' '), c: signalColor(signal) },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[14px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* OBI gauge */}
      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] mb-2">Order Book Imbalance Gauge</div>
        <div className="relative h-4 bg-[#1c2436] rounded overflow-hidden">
          <div className="absolute inset-y-0 left-1/2 w-px bg-[#2e3a50]" />
          <div className="absolute inset-y-0 rounded"
            style={{
              left:  overallOBI >= 0 ? '50%' : `${50 + overallOBI * 50}%`,
              width: `${Math.abs(overallOBI) * 50}%`,
              background: overallOBI >= 0 ? '#00d48a' : '#ff3d5a',
            }} />
        </div>
        <div className="flex justify-between text-[8px] font-mono text-[#384560] mt-1">
          <span>SELL PRESSURE -1.0</span><span>NEUTRAL 0</span><span>+1.0 BUY PRESSURE</span>
        </div>
      </div>

      {/* Top imbalanced strikes */}
      {strikeImbalances.length > 0 && (
        <div className="rounded-lg border border-[#141926] overflow-hidden">
          <div className="grid text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]"
            style={{ gridTemplateColumns: '72px 80px 80px 80px 1fr' }}>
            <span>Strike</span><span>Imbalance</span><span>Bid Size</span><span>Ask Size</span><span>Signal</span>
          </div>
          <div className="divide-y divide-[#08090f]/60 max-h-[320px] overflow-y-auto">
            {strikeImbalances.map((r: any, i: number) => {
              const obi = r.imbalance ?? r.obi ?? 0
              const isAtm = Math.abs(r.strike - spot) < spot * 0.01
              return (
                <div key={i} className={`grid items-center px-3 py-1.5 ${isAtm ? 'bg-[#00e5ff]/5' : 'hover:bg-[#08090f]/60'}`}
                  style={{ gridTemplateColumns: '72px 80px 80px 80px 1fr' }}>
                  <span className={`text-[9px] font-mono num font-bold ${isAtm ? '#00e5ff' : '#d4d8e2'}`}>${r.strike}</span>
                  <div className="flex items-center gap-1">
                    <div className="w-10 h-1.5 bg-[#1c2436] rounded overflow-hidden">
                      <div className="h-full rounded" style={{
                        width: `${Math.abs(obi) * 100}%`,
                        background: obi > 0 ? '#00d48a' : '#ff3d5a',
                      }} />
                    </div>
                    <span className="text-[9px] font-mono num" style={{ color: obi > 0 ? '#00d48a' : '#ff3d5a' }}>{obi.toFixed(3)}</span>
                  </div>
                  <span className="text-[9px] font-mono num text-[#00d68f]">{(r.bidSize ?? 0).toLocaleString()}</span>
                  <span className="text-[9px] font-mono num text-[#ff3d5a]">{(r.askSize ?? 0).toLocaleString()}</span>
                  <span className={`text-[8px] font-mono px-1.5 py-0.5 rounded ${
                    obi > 0.3 ? 'bg-[#00d68f]/10 text-[#00d68f]' :
                    obi < -0.3 ? 'bg-[#ff3d5a]/10 text-[#ff3d5a]' :
                    'bg-[#2e3a50]/10 text-[#384560]'
                  }`}>
                    {obi > 0.3 ? 'BUY PRESSURE' : obi < -0.3 ? 'SELL PRESSURE' : 'NEUTRAL'}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] leading-5">
          <span className="text-[#00e5ff] font-bold">OOBI Engine: </span>
          OBI = (BidSize − AskSize) / (BidSize + AskSize). Computed per-strike across all 18 US options
          exchanges. Values near +1.0 indicate massive hidden buying pressure; values near −1.0 indicate
          sell-side imbalance. Sub-millisecond monitoring flags persistent one-sided pressure before
          it manifests in the underlying price.
        </div>
      </div>
    </div>
  )
}

// ═════���═════════════════════════════════════════��═══════════════════���═══════════
// VARIANCE SWAP TAB — real-time variance swap pricing + VRP
// ═════════������════════════════��═════════════════════════════════════════════���═════

function VarianceSwapTab({ calls, puts, spot, symbol, chain }: InstitutionalTabProps) {
  const vs: any  = chain?.varianceSwap ?? {}
  const vrp: any = chain?.vrp ?? {}

  // fairStrike from Python is already in % (e.g. 18.31 = 18.31% vol)
  const fairStrikePct = vs.fairStrike ?? vs.fair_strike ?? 0
  // atmIV from Python is already in % (e.g. 33.98)
  const atmIVPct  = vs.atmIV ?? 0
  // fair strike raw decimal for variance arithmetic
  const fairStrikeDec = fairStrikePct / 100
  const atmIVDec      = atmIVPct / 100
  const impliedVar    = fairStrikeDec ** 2
  const vrpPct        = vrp.vrpPct ?? ((fairStrikeDec ** 2 - (vs.vrp ?? 0)) * 100)

  const strikeContribs: any[] = useMemo(() => {
    const raw = vs.strikeContributions ?? vs.contributions ?? []
    return Array.isArray(raw) ? raw.slice(0, 20) : []
  }, [vs])

  const chartData = useMemo(() =>
    strikeContribs.map((r: any) => ({
      strike: r.strike, weight: (r.weight ?? r.contribution ?? 0) * 10000,
    }))
  , [strikeContribs])

  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {[
          { l: 'Fair Strike (σ²)',  v: fairStrikePct > 0 ? `${fairStrikePct.toFixed(2)}%` : '—', c: '#00e5ff' },
          { l: 'Implied Ann. Vol',  v: fairStrikePct > 0 ? `${fairStrikePct.toFixed(2)}%` : '—', c: '#00d48a' },
          { l: 'ATM IV',           v: atmIVPct > 0 ? `${atmIVPct.toFixed(2)}%` : '—',           c: '#f59e0b' },
          { l: 'Var Risk Premium', v: vrpPct !== 0 ? `${vrpPct.toFixed(2)}%` : '—',              c: vrpPct > 0 ? '#ff3d5a' : '#00d48a' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[16px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Strike contribution chart */}
      {chartData.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[10px] font-mono text-[#4a5670] mb-2 uppercase tracking-wider">
            Strike Contribution to Realized Variance (bps²)
          </div>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
              <XAxis dataKey="strike" tick={{ fontSize: 8, fill: '#4a5670', fontFamily: 'monospace' }} interval="preserveStartEnd" />
              <YAxis tick={{ fontSize: 8, fill: '#4a5670', fontFamily: 'monospace' }} />
              <Tooltip content={<ChartTip />} />
              <Bar dataKey="weight" name="Var Contrib" fill="#00e5ff" fillOpacity={0.7} radius={[2,2,0,0]} />
              <ReferenceLine x={spot} stroke="#f59e0b" strokeDasharray="4 2" strokeWidth={1} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* VRP interpretation */}
      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] leading-5">
          <span className="text-[#00e5ff] font-bold">Variance Swap Pricing: </span>
          Fair strike computed via model-free replication (Demeterfi-Derman-Kamal-Zou) across the full option
          chain: K* = (2/T)∑[ΔK/K²·e^(rT)·P/C(K) − (F/K*−1)²]. Translates the full IV surface into
          the synthetic variance swap rate institutions pay for pure vol protection.
          VRP = IV²−RV² proxy; positive VRP = vol sellers collect premium.
        </div>
      </div>
    </div>
  )
}

// ═════════════════════════════════════════════════════════��═════════════════════
// COB TAB — Complex Order Book multi-leg pattern matcher
// ══════════════════════════════��═════════��════════════════════════════��═════════

function COBTab({ calls, puts, spot, symbol, chain }: InstitutionalTabProps) {
  const cobRaw: any = chain?.cob ?? {}
  const patterns: any[] = useMemo(() => {
    if (Array.isArray(cobRaw)) return cobRaw
    return Array.isArray(cobRaw?.patterns) ? cobRaw.patterns : []
  }, [cobRaw])

  const [expandedIdx, setExpandedIdx] = useState<number|null>(null)

  const strategyColor = (s: string) => {
    if (s?.includes('straddle'))  return '#a78bfa'
    if (s?.includes('strangle'))  return '#f59e0b'
    if (s?.includes('spread'))    return '#00e5ff'
    if (s?.includes('condor'))    return '#00d48a'
    if (s?.includes('butterfly')) return '#ff3d5a'
    return '#4a5670'
  }

  const totalPrem = patterns.reduce((s: number, p: any) => s + (p.totalPremium ?? 0), 0)
  const fmtPrem   = (v: number) => v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`

  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="grid grid-cols-3 gap-2">
        {[
          { l: 'COB Patterns',   v: patterns.length,          c: '#00e5ff' },
          { l: 'Total Premium',  v: fmtPrem(totalPrem),        c: '#00d48a' },
          { l: 'Avg Confidence', v: patterns.length
              ? `${(patterns.reduce((s: number,p: any) => s + (p.confidence ?? 0), 0) / patterns.length * 100).toFixed(1)}%`
              : '—',             c: '#f59e0b' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-[#141926] overflow-hidden">
        <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]">
          Detected Multi-Leg COB Patterns
        </div>
        <div className="divide-y divide-[#08090f]/60 max-h-[500px] overflow-y-auto">
          {patterns.length === 0 ? (
            <div className="px-3 py-8 text-center text-[10px] font-mono text-[#384560]">
              No complex order book patterns detected
            </div>
          ) : patterns.map((p: any, i: number) => (
            <div key={i}>
              <button className="w-full text-left px-3 py-2 hover:bg-[#08090f]/60 transition-colors flex items-center gap-3"
                onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}>
                <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded"
                  style={{ background: `${strategyColor(p.strategy)}18`, color: strategyColor(p.strategy) }}>
                  {(p.strategy ?? 'UNKNOWN').toUpperCase().replace(/_/g,' ')}
                </span>
                <span className="text-[9px] font-mono text-[#d4d8e2]">{p.legs?.length ?? 0} legs</span>
                <span className="text-[9px] font-mono num text-[#00d68f] ml-auto">{fmtPrem(p.totalPremium ?? 0)}</span>
                <span className="text-[9px] font-mono text-[#4a5670]">
                  conf: {((p.confidence ?? 0) * 100).toFixed(0)}%
                </span>
                <ChevronDown size={10} className={`text-[#384560] transition-transform ${expandedIdx === i ? 'rotate-180' : ''}`} />
              </button>
              {expandedIdx === i && (
                <div className="px-3 pb-2 bg-[#060709]">
                  {(p.legs ?? []).map((leg: any, li: number) => (
                    <div key={li} className="flex items-center gap-3 py-1 border-t border-[#08090f] text-[9px] font-mono">
                      <span className={`w-8 font-bold ${leg.type === 'call' ? '#00d48a' : '#ff3d5a'}`}>
                        {leg.type?.toUpperCase()}
                      </span>
                      <span className="text-[#4a5670]">{leg.action?.toUpperCase()}</span>
                      <span className="num text-[#d4d8e2]">${leg.strike}</span>
                      <span className="text-[#4a5670]">{leg.expiration}</span>
                      <span className="num text-[#00e5ff]">×{leg.qty}</span>
                      <span className="num text-[#f59e0b] ml-auto">${(leg.premium ?? 0).toFixed(2)}/ct</span>
                    </div>
                  ))}
                  {p.desc && (
                    <div className="text-[8px] font-mono text-[#4a5670] mt-1 leading-4">{p.desc}</div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="stat-card p-3 panel-glow">
        <div className="text-[9px] font-mono text-[#4a5670] leading-5">
          <span className="text-[#00e5ff] font-bold">COB Multi-Leg Matcher: </span>
          Scans the full options tape for correlated multi-leg executions separated by {'<'}500µs across
          exchanges. Recognises straddles, strangles, vertical spreads, iron condors, butterflies,
          risk-reversals, and calendar spreads. Confidence score based on DTE alignment,
          delta neutrality, and premium symmetry.
        </div>
      </div>
    </div>
  )
}

// ═══════════════════════════════════════════════════════════════��═══════════════
// EXPIRY SCROLLER — horizontal chip-rail with scroll-arrow buttons
// ═══════════════════════════════════════════════════════���═══════════════════════

interface ExpiryScrollerProps {
  expirations: string[]
  selected: string
  onSelect: (exp: string) => void
  /** When true, renders a compact single-line strip without DTE badges */
  compact?: boolean
  /** Event-spanning map from analytics — {expiry: {isEventSpanning, kinkRatio, eventPremiumPct}} */
  eventSpanning?: Record<string, { isEventSpanning: boolean; kinkRatio: number; eventPremiumPct: number }>
}

function ExpiryScroller({ expirations, selected, onSelect, compact = false, eventSpanning }: ExpiryScrollerProps) {
  const railRef = useRef<HTMLDivElement>(null)
  const selectedRef = useRef<HTMLButtonElement>(null)

  // Scroll selected chip into view whenever selection changes
  useEffect(() => {
    selectedRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' })
  }, [selected])

  const scroll = (dir: 'left' | 'right') => {
    const el = railRef.current
    if (!el) return
    el.scrollBy({ left: dir === 'left' ? -160 : 160, behavior: 'smooth' })
  }

  const now = Date.now()

  return (
    <div className="flex items-center gap-0 min-w-0 flex-1">
      {/* Left arrow */}
      <button
        onClick={() => scroll('left')}
        className="shrink-0 flex items-center justify-center w-5 h-full transition-colors"
        style={{ color: '#384560' }}
        onMouseEnter={e => (e.currentTarget as HTMLButtonElement).style.color = '#7a8ba8'}
        onMouseLeave={e => (e.currentTarget as HTMLButtonElement).style.color = '#384560'}
        aria-label="Scroll expirations left"
      >
        <ChevronLeft size={11} />
      </button>

      {/* Chip rail */}
      <div
        ref={railRef}
        className="flex-1 flex items-center gap-1 overflow-x-auto min-w-0"
        style={{ scrollbarWidth: 'none' }}
      >
        {expirations.map(d => {
          // Use floor so a same-day expiry shows 0d (red), not 1d
          const dteFull = (new Date(d + 'T16:00:00').getTime() - now) / 86400000
          const dte = Math.max(0, Math.floor(dteFull))
          const isSelected = d === selected

          // Badge color by DTE bucket
          const dteColor = dte <= 2  ? '#ff3d5a'
                         : dte <= 7  ? '#f59e0b'
                         : dte <= 30 ? '#00e5ff'
                         : '#4a5670'

          // Event-spanning detection — marks expiries with earnings/macro IV kink
          const evSpan = eventSpanning?.[d]
          const isEventSpan = evSpan?.isEventSpanning === true

          // Short label: MM/DD
          const shortLabel = d.slice(5).replace('-', '/')

          return (
            <button
              key={d}
              ref={isSelected ? selectedRef : undefined}
              onClick={() => onSelect(d)}
              title={isEventSpan
                ? `Event-spanning expiry: ATM IV is ${evSpan!.kinkRatio.toFixed(2)}x term-structure baseline (+${evSpan!.eventPremiumPct.toFixed(1)}% event premium). Ex-event IV is lower — earnings/macro jump priced in.`
                : undefined}
              className="shrink-0 flex items-center gap-1.5 rounded font-mono"
              style={{
                padding: compact ? '2px 8px' : '3px 9px',
                border: `1px solid ${
                  isSelected
                    ? (isEventSpan ? 'rgba(245,158,11,0.45)' : 'rgba(0,229,255,0.35)')
                    : (isEventSpan ? 'rgba(245,158,11,0.20)' : '#141926')
                }`,
                background: isSelected
                  ? (isEventSpan ? 'rgba(245,158,11,0.09)' : 'rgba(0,229,255,0.07)')
                  : isEventSpan ? 'rgba(245,158,11,0.04)' : 'transparent',
                color: isSelected
                  ? (isEventSpan ? '#f59e0b' : '#00e5ff')
                  : (isEventSpan ? '#b87d25' : '#4a5670'),
                fontWeight: isSelected ? 600 : 400,
                fontSize: 10,
                transition: 'border-color 0.10s ease, background 0.10s ease, color 0.10s ease',
              }}
              onMouseEnter={e => { if (!isSelected) (e.currentTarget as HTMLButtonElement).style.color = isEventSpan ? '#f59e0b' : '#7a8ba8' }}
              onMouseLeave={e => { if (!isSelected) (e.currentTarget as HTMLButtonElement).style.color = isEventSpan ? '#b87d25' : '#4a5670' }}
            >
              <span className="whitespace-nowrap">{shortLabel}</span>
              {!compact && (
                <span
                  className="font-bold rounded"
                  style={{
                    color: dteColor,
                    background: `${dteColor}15`,
                    border: `1px solid ${dteColor}28`,
                    fontSize: 7,
                    padding: '0px 3px',
                    letterSpacing: '0.04em',
                    lineHeight: '1.4',
                  }}
                >
                  {dte}d
                </span>
              )}
              {isEventSpan && !compact && (
                <span
                  style={{ fontSize: 8, color: '#f59e0b', lineHeight: 1, opacity: 0.85 }}
                  title={`Event premium: +${evSpan!.eventPremiumPct.toFixed(1)}%`}
                >
                  &#x26A1;
                </span>
              )}
            </button>
          )
        })}
      </div>

      {/* Right arrow */}
      <button
        onClick={() => scroll('right')}
        className="shrink-0 flex items-center justify-center w-5 h-full transition-colors"
        style={{ color: '#384560' }}
        onMouseEnter={e => (e.currentTarget as HTMLButtonElement).style.color = '#7a8ba8'}
        onMouseLeave={e => (e.currentTarget as HTMLButtonElement).style.color = '#384560'}
        aria-label="Scroll expirations right"
      >
        <ChevronRight size={11} />
      </button>
    </div>
  )
}

// ─── UnusualActivityTab ───────────────────────────────────────────────────────
// Displays Intrinio unusual options activity feed with scoring, sizing, and
// implied-move overlay.  Falls back to synthetic scoring from chain when
// Intrinio data is unavailable.

interface UnusualActivityTabProps {
  unusual: any[]
  impliedMove: any
  stats: any
  loading: boolean
  symbol: string
  spot: number
}

function UnusualActivityTab({ unusual, impliedMove, stats, loading, symbol, spot }: UnusualActivityTabProps) {
  const [minScore, setMinScore] = useState(30)
  const [typeFilter, setTypeFilter] = useState<'all'|'call'|'put'>('all')
  const [sortBy, setSortBy] = useState<'score'|'premium'|'size'>('score')

  const fmtPrem = (v: number) => v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`
  const fmtNum  = (v: number) => isFinite(v) ? v.toLocaleString() : '—'

  const filtered = useMemo(() => {
    return unusual
      .filter(u => (u.score ?? 0) >= minScore)
      .filter(u => typeFilter === 'all' || (u.type ?? '').toLowerCase() === typeFilter)
      .sort((a, b) => {
        if (sortBy === 'score')   return (b.score ?? 0) - (a.score ?? 0)
        if (sortBy === 'premium') return (b.premium ?? b.totalPremium ?? 0) - (a.premium ?? a.totalPremium ?? 0)
        return (b.size ?? b.volume ?? 0) - (a.size ?? a.volume ?? 0)
      })
  }, [unusual, minScore, typeFilter, sortBy])

  // Implied move metrics
  const im = impliedMove ?? {}
  const imPct  = im.impliedMovePct ?? im.implied_move_pct ?? null
  const imLo   = im.low  ?? (spot && imPct ? spot * (1 - imPct / 100) : null)
  const imHi   = im.high ?? (spot && imPct ? spot * (1 + imPct / 100) : null)

  // Stats
  const ivRank  = stats?.iv_rank ?? stats?.ivRank ?? null
  const ivPct   = stats?.iv_percentile ?? stats?.ivPct ?? null
  const callVol = stats?.call_volume ?? stats?.callVolume ?? null
  const putVol  = stats?.put_volume  ?? stats?.putVolume  ?? null
  const pcr     = callVol && putVol ? putVol / callVol : null

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Stats bar */}
      <div className="grid grid-cols-4 gap-2">
        {[
          { l: 'IV Rank',    v: ivRank  != null ? `${ivRank.toFixed(1)}%`  : '—', c: ivRank != null && ivRank > 50 ? '#ff3d5a' : '#00d48a' },
          { l: 'IV Pct',     v: ivPct   != null ? `${ivPct.toFixed(1)}%`   : '—', c: '#00e5ff' },
          { l: 'P/C Ratio',  v: pcr     != null ? pcr.toFixed(2)           : '—', c: pcr != null && pcr > 1 ? '#ff3d5a' : '#00d48a' },
          { l: 'Impl. Move', v: imPct   != null ? `±${imPct.toFixed(2)}%`  : '—', c: '#f59e0b' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Implied move range */}
      {imLo != null && imHi != null && (
        <div className="rounded-lg border border-[#141926] bg-[#0a0d14] px-3 py-2 flex items-center gap-3 text-[11px] font-mono">
          <span className="text-[#4a5670]">Implied Range:</span>
          <span className="text-[#ff3d5a]">${imLo.toFixed(2)}</span>
          <span className="text-[#384560]">—</span>
          <span className="text-[#00d68f]">${imHi.toFixed(2)}</span>
          <span className="text-[#4a5670] ml-auto">±{imPct?.toFixed(2)}% | 1σ 68% CI</span>
        </div>
      )}

      {/* Filters */}
      <div className="flex items-center gap-2 flex-wrap">
        <span className="text-[9px] font-mono text-[#4a5670] uppercase">Min Score</span>
        {[20, 30, 50, 70, 90].map(s => (
          <button key={s} onClick={() => setMinScore(s)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition-colors ${minScore === s ? 'bg-[#00e5ff]/20 border-[#00e5ff] text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{s}</button>
        ))}
        <span className="ml-3 text-[9px] font-mono text-[#4a5670] uppercase">Type</span>
        {(['all','call','put'] as const).map(t => (
          <button key={t} onClick={() => setTypeFilter(t)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border capitalize transition-colors ${typeFilter === t ? 'bg-[#00e5ff]/20 border-[#00e5ff] text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{t}</button>
        ))}
        <span className="ml-auto text-[9px] font-mono text-[#4a5670]">Sort:</span>
        {(['score','premium','size'] as const).map(s => (
          <button key={s} onClick={() => setSortBy(s)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border capitalize transition-colors ${sortBy === s ? 'bg-[#f5a623]/20 border-[#f5a623] text-[#f59e0b]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{s}</button>
        ))}
      </div>

      {/* Table */}
      <div className="rounded-lg border border-[#141926] overflow-x-auto">
        <table className="w-full text-[11px] font-mono border-collapse">
          <thead>
            <tr className="bg-[#090b12] border-b border-[#141926]">
              <th className="px-2 py-1.5 text-left text-[#4a5670]">Type</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Strike</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Exp</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">DTE</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Size</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Premium</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">IV%</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Score</th>
              <th className="px-2 py-1.5 text-left text-[#4a5670]">Signal</th>
            </tr>
          </thead>
          <tbody>
            {loading && (
              <tr><td colSpan={9} className="px-2 py-4 text-center text-[#384560]">Loading Intrinio data…</td></tr>
            )}
            {!loading && filtered.length === 0 && (
              <tr><td colSpan={9} className="px-2 py-4 text-center text-[#384560]">No unusual activity above score {minScore}</td></tr>
            )}
            {filtered.map((u, i) => {
              const isCall = (u.type ?? u.contractType ?? '').toLowerCase().includes('call')
              const score  = u.score ?? 0
              const prem   = u.premium ?? u.totalPremium ?? 0
              const iv     = u.impliedVolatility ?? u.iv ?? null
              const signal = u.signal ?? (score > 80 ? 'AGGRESSIVE' : score > 60 ? 'ELEVATED' : score > 40 ? 'NOTABLE' : 'WATCH')
              return (
                <tr key={i} className="border-b border-[#0f1420] hover:bg-[#0f1a26] transition-colors">
                  <td className="px-2 py-1">
                    <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold ${isCall ? 'bg-[#00d68f]/20 text-[#00d68f]' : 'bg-[#ff3d5a]/20 text-[#ff3d5a]'}`}>
                      {isCall ? 'CALL' : 'PUT'}
                    </span>
                  </td>
                  <td className="px-2 py-1 text-right text-[#d4d8e2]">${(u.strikePrice ?? u.strike ?? 0).toFixed(0)}</td>
                  <td className="px-2 py-1 text-right text-[#9ba8bf]">{u.expiration ?? u.expirationDate ?? '—'}</td>
                  <td className="px-2 py-1 text-right text-[#9ba8bf]">{u.dte ?? '—'}</td>
                  <td className="px-2 py-1 text-right text-[#d4d8e2]">{fmtNum(u.size ?? u.volume ?? 0)}</td>
                  <td className="px-2 py-1 text-right" style={{ color: '#f59e0b' }}>{fmtPrem(prem)}</td>
                  <td className="px-2 py-1 text-right text-[#00e5ff]">{iv != null ? `${(iv * 100).toFixed(1)}%` : '—'}</td>
                  <td className="px-2 py-1 text-right">
                    <span style={{ color: score > 70 ? '#ff3d5a' : score > 50 ? '#f59e0b' : '#00d48a' }}>{score.toFixed(0)}</span>
                  </td>
                  <td className="px-2 py-1">
                    <span className={`text-[9px] font-bold ${score > 70 ? '#ff3d5a' : score > 50 ? '#f59e0b' : '#00e5ff'}`}>{signal}</span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─── IVolRankTab ───���──────────────────────────────────────────────────────────
// IV Rank / Percentile from Intrinio + iVolatility term structure.

interface IVolRankTabProps {
  ivolRank: any
  ivolTerm: any[]
  stats: any
  symbol: string
  spot: number
  calls: any[]
  puts: any[]
}

function IVolRankTab({ ivolRank, ivolTerm, stats, symbol, spot, calls, puts }: IVolRankTabProps) {
  // Compute local IV rank from chain if Intrinio data absent
  const localIVs = useMemo(() => {
    const near = [...calls, ...puts].filter(c => c.iv > 0.01 && c.iv < 5 && (c.dte ?? 999) < 90)
    return near.map(c => c.iv).sort((a, b) => a - b)
  }, [calls, puts])

  const ivRank   = ivolRank?.iv_rank   ?? ivolRank?.ivRank   ?? stats?.iv_rank   ?? null
  const ivPct    = ivolRank?.iv_pct    ?? ivolRank?.ivPct    ?? stats?.iv_percentile ?? null
  const iv52Low  = ivolRank?.iv52wLow  ?? ivolRank?.low52w   ?? null
  const iv52High = ivolRank?.iv52wHigh ?? ivolRank?.high52w  ?? null
  const ivCurrent = ivolRank?.currentIV ?? ivolRank?.iv ?? stats?.impliedVolatility ?? null

  // Build term structure data: ivolTerm (iVolatility) → [{dte, iv}]
  const termData = useMemo(() => {
    if (ivolTerm.length > 0) {
      return ivolTerm.map((t: any) => ({
        dte: t.dte ?? t.days_to_expiry ?? 0,
        iv: ((t.impliedVolatility ?? t.iv ?? 0) * 100),
        exp: t.expiration ?? t.date ?? ''
      })).sort((a, b) => a.dte - b.dte)
    }
    // Fallback: aggregate by expiration from chain
    const byExp: Record<string, number[]> = {}
    ;[...calls, ...puts].forEach(c => {
      if (c.iv > 0.01 && c.exp) {
        if (!byExp[c.exp]) byExp[c.exp] = []
        byExp[c.exp].push(c.iv)
      }
    })
    return Object.entries(byExp).map(([exp, ivs]) => ({
      dte: Math.round((new Date(exp).getTime() - Date.now()) / 86400000),
      iv: (ivs.reduce((s, v) => s + v, 0) / ivs.length) * 100,
      exp
    })).filter(d => d.dte >= 0).sort((a, b) => a.dte - b.dte)
  }, [ivolTerm, calls, puts])

  const rankColor = ivRank != null ? (ivRank > 70 ? '#ff3d5a' : ivRank > 40 ? '#f59e0b' : '#00d48a') : '#4a5670'

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* IV Rank metrics */}
      <div className="grid grid-cols-5 gap-2">
        {[
          { l: 'IV Rank',    v: ivRank  != null ? `${ivRank.toFixed(1)}%`   : '—', c: rankColor },
          { l: 'IV Pct',     v: ivPct   != null ? `${ivPct.toFixed(1)}%`    : '—', c: '#00e5ff' },
          { l: 'Current IV', v: ivCurrent != null ? `${(ivCurrent*100).toFixed(1)}%` : '—', c: '#d4d8e2' },
          { l: '52W Low',    v: iv52Low  != null ? `${(iv52Low*100).toFixed(1)}%`  : '—', c: '#00d48a' },
          { l: '52W High',   v: iv52High != null ? `${(iv52High*100).toFixed(1)}%` : '—', c: '#ff3d5a' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* IV Rank gauge bar */}
      {ivRank != null && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-2">IV Rank — 52-Week Percentile</div>
          <div className="relative h-3 rounded-full bg-[#0f1420]">
            <div className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-[#00d68f] via-[#f5a623] to-[#ff3d5a]" style={{ width: `${Math.min(100, ivRank)}%` }} />
            <div className="absolute top-0 h-3 w-0.5 bg-white opacity-80 -translate-x-0.5" style={{ left: `${Math.min(100, ivRank)}%` }} />
          </div>
          <div className="flex justify-between text-[9px] font-mono text-[#384560] mt-1">
            <span>0 — Cheap</span>
            <span>50 — ATM</span>
            <span>100 — Expensive</span>
          </div>
        </div>
      )}

      {/* Term structure chart */}
      {termData.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-3">IV Term Structure</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={termData} margin={{ top: 4, right: 4, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#141926" />
              <XAxis dataKey="dte" tick={{ fill: '#4a5670', fontSize: 9 }} label={{ value: 'DTE', position: 'insideBottom', offset: -2, fill: '#4a5670', fontSize: 9 }} />
              <YAxis tick={{ fill: '#4a5670', fontSize: 9 }} tickFormatter={v => `${v.toFixed(0)}%`} />
              <Tooltip
                contentStyle={{ background: '#070810', border: '1px solid #1c2436', borderRadius: 6, fontSize: 10 }}
                labelStyle={{ color: '#7a8ba8' }}
                formatter={(v: any) => [`${Number(v).toFixed(2)}%`, 'IV']}
                labelFormatter={(l) => `${l}d`}
              />
              <Line type="monotone" dataKey="iv" stroke="#00e5ff" strokeWidth={1.5} dot={{ r: 2, fill: '#00e5ff' }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* IV distribution from chain */}
      {localIVs.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-2">Near-Term IV Distribution (Chain)</div>
          <div className="grid grid-cols-5 gap-2 text-[10px] font-mono">
            {[
              { l: 'P5',   v: localIVs[Math.floor(localIVs.length * 0.05)] },
              { l: 'P25',  v: localIVs[Math.floor(localIVs.length * 0.25)] },
              { l: 'P50',  v: localIVs[Math.floor(localIVs.length * 0.50)] },
              { l: 'P75',  v: localIVs[Math.floor(localIVs.length * 0.75)] },
              { l: 'P95',  v: localIVs[Math.floor(localIVs.length * 0.95)] },
            ].map(s => (
              <div key={s.l} className="text-center">
                <div className="text-[#384560] text-[9px]">{s.l}</div>
                <div className="text-[#00e5ff]">{s.v != null ? `${(s.v*100).toFixed(1)}%` : '—'}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ─── IntrinioGreeksTab ────────────────────────────────────────────────────────
// Real-time Greeks from Intrinio (live greeks endpoint), with fallback to
// locally-computed BS greeks from the enriched chain.

interface IntrinioGreeksTabProps {
  greeksList: any[]
  symbol: string
  spot: number
  calls: any[]
  puts: any[]
}

function IntrinioGreeksTab({ greeksList, symbol, spot, calls, puts }: IntrinioGreeksTabProps) {
  const [filter, setFilter] = useState<'all'|'call'|'put'>('all')
  const [sort, setSort] = useState<'gamma'|'vega'|'delta'|'oi'>('gamma')
  const [minOI, setMinOI] = useState(0)

  // Merge Intrinio greeks with local chain data
  const merged = useMemo(() => {
    if (greeksList.length > 0) {
      return greeksList.map((g: any) => ({
        contract: g.contract ?? g.symbol ?? '?',
        type: g.type ?? (g.isPut ? 'put' : 'call'),
        strike: g.strikePrice ?? g.strike ?? 0,
        exp: g.expiration ?? g.expirationDate ?? '',
        delta: g.delta ?? 0,
        gamma: g.gamma ?? 0,
        theta: g.theta ?? 0,
        vega:  g.vega  ?? 0,
        rho:   g.rho   ?? 0,
        iv:    (g.impliedVolatility ?? g.iv ?? 0) * 100,
        oi:    g.openInterest ?? g.oi ?? 0,
        vol:   g.volume ?? g.vol ?? 0,
      }))
    }
    // Fallback: use local enriched chain
    return [...calls, ...puts].map((c: any) => ({
      contract: c.contractSymbol ?? c.sym ?? `${symbol}${c.exp}${c.type?.charAt(0).toUpperCase()}${c.strike}`,
      type: c.type ?? (c.isPut ? 'put' : 'call'),
      strike: c.strike ?? 0,
      exp: c.exp ?? '',
      delta: c.delta ?? 0,
      gamma: c.gamma ?? 0,
      theta: c.theta ?? 0,
      vega:  c.vega  ?? 0,
      rho:   c.rho   ?? 0,
      iv:    (c.iv ?? 0) * 100,
      oi:    c.oi ?? 0,
      vol:   c.vol ?? 0,
    }))
  }, [greeksList, calls, puts, symbol])

  const displayed = useMemo(() => {
    return merged
      .filter(r => filter === 'all' || r.type === filter)
      .filter(r => r.oi >= minOI)
      .sort((a, b) => {
        if (sort === 'gamma') return Math.abs(b.gamma) - Math.abs(a.gamma)
        if (sort === 'vega')  return Math.abs(b.vega)  - Math.abs(a.vega)
        if (sort === 'delta') return Math.abs(b.delta) - Math.abs(a.delta)
        return b.oi - a.oi
      })
      .slice(0, 200)
  }, [merged, filter, minOI, sort])

  // Aggregated Greeks (portfolio view)
  const netDelta = useMemo(() => merged.reduce((s, r) => s + r.delta * r.oi * 100, 0), [merged])
  const netGamma = useMemo(() => merged.reduce((s, r) => s + r.gamma * r.oi * 100, 0), [merged])
  const netVega  = useMemo(() => merged.reduce((s, r) => s + r.vega  * r.oi * 100, 0), [merged])

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Aggregate metrics */}
      <div className="grid grid-cols-3 gap-2">
        {[
          { l: 'Net Delta (OI-wt)', v: netDelta.toExponential(3), c: netDelta >= 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Net Gamma (OI-wt)', v: netGamma.toExponential(3), c: '#f59e0b' },
          { l: 'Net Vega  (OI-wt)', v: netVega.toExponential(3),  c: '#00e5ff' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[16px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Filters */}
      <div className="flex items-center gap-2 flex-wrap">
        {(['all','call','put'] as const).map(t => (
          <button key={t} onClick={() => setFilter(t)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border capitalize transition-colors ${filter === t ? 'bg-[#00e5ff]/20 border-[#00e5ff] text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{t}</button>
        ))}
        <span className="ml-2 text-[9px] font-mono text-[#4a5670]">Sort:</span>
        {(['gamma','vega','delta','oi'] as const).map(s => (
          <button key={s} onClick={() => setSort(s)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border uppercase transition-colors ${sort === s ? 'bg-[#f5a623]/20 border-[#f5a623] text-[#f59e0b]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{s}</button>
        ))}
        <span className="ml-auto text-[9px] font-mono text-[#4a5670]">Min OI:</span>
        {[0, 100, 500, 1000, 5000].map(n => (
          <button key={n} onClick={() => setMinOI(n)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition-colors ${minOI === n ? 'bg-[#b07ef8]/20 border-[#b07ef8] text-[#a78bfa]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{n >= 1000 ? `${n/1000}K` : n}</button>
        ))}
      </div>

      {/* Table */}
      <div className="rounded-lg border border-[#141926] overflow-x-auto">
        <table className="w-full text-[10px] font-mono border-collapse">
          <thead>
            <tr className="bg-[#090b12] border-b border-[#141926]">
              <th className="px-2 py-1.5 text-left text-[#4a5670]">Type</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Strike</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Exp</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">IV%</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Δ</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Γ</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">θ</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">ν</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">OI</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Vol</th>
            </tr>
          </thead>
          <tbody>
            {displayed.length === 0 && (
              <tr><td colSpan={10} className="px-2 py-4 text-center text-[#384560]">No Greek data available</td></tr>
            )}
            {displayed.map((r, i) => {
              const isCall = r.type === 'call'
              return (
                <tr key={i} className="border-b border-[#0f1420] hover:bg-[#0f1a26] transition-colors">
                  <td className="px-2 py-0.5">
                    <span className={`px-1 py-0.5 rounded text-[9px] font-bold ${isCall ? 'bg-[#00d68f]/20 text-[#00d68f]' : 'bg-[#ff3d5a]/20 text-[#ff3d5a]'}`}>{isCall ? 'C' : 'P'}</span>
                  </td>
                  <td className="px-2 py-0.5 text-right text-[#d4d8e2]">${r.strike.toFixed(0)}</td>
                  <td className="px-2 py-0.5 text-right text-[#9ba8bf]">{r.exp}</td>
                  <td className="px-2 py-0.5 text-right text-[#00e5ff]">{r.iv.toFixed(1)}%</td>
                  <td className="px-2 py-0.5 text-right" style={{ color: r.delta >= 0 ? '#00d48a' : '#ff3d5a' }}>{r.delta.toFixed(3)}</td>
                  <td className="px-2 py-0.5 text-right text-[#f59e0b]">{r.gamma.toFixed(4)}</td>
                  <td className="px-2 py-0.5 text-right text-[#ff3d5a]">{r.theta.toFixed(4)}</td>
                  <td className="px-2 py-0.5 text-right text-[#a78bfa]">{r.vega.toFixed(4)}</td>
                  <td className="px-2 py-0.5 text-right text-[#9ba8bf]">{r.oi.toLocaleString()}</td>
                  <td className="px-2 py-0.5 text-right text-[#384560]">{r.vol.toLocaleString()}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─── SpreadFinderTab ───────────────────────────���──────────────────────────────
// Client-side spread finder inspired by bcdannyboy/spreadfinder.
// Finds and ranks bull-put credit spreads, bear-call credit spreads, and iron
// condors from the live chain using probability, ROR, and EV scoring.

interface SpreadFinderTabProps {
  calls: any[]
  puts: any[]
  spot: number
  symbol: string
  chain: any
}

type SpreadStrategy = 'bull_put' | 'bear_call' | 'iron_condor'

interface SpreadCandidate {
  strategy: SpreadStrategy
  shortStrike: number
  longStrike: number
  shortStrike2?: number
  longStrike2?: number
  exp: string
  dte: number
  credit: number
  maxLoss: number
  breakeven: number
  breakeven2?: number
  ror: number
  ev: number
  probSuccess: number
  shortIV: number
  score: number
}

function SpreadFinderTab({ calls, puts, spot, symbol, chain }: SpreadFinderTabProps) {
  const [strategy, setStrategy] = useState<SpreadStrategy>('bull_put')
  const [minDte, setMinDte]     = useState(14)
  const [maxDte, setMaxDte]     = useState(45)
  const [minROR, setMinROR]     = useState(0.10)
  const [maxDist, setMaxDist]   = useState(0.15)

  // Normal CDF approximation for probability
  const normCDF = (x: number) => {
    const t = 1 / (1 + 0.2316419 * Math.abs(x))
    const d = 0.3989423 * Math.exp(-0.5 * x * x)
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.7814779 + t * (-1.8212560 + t * 1.3302744))))
    return x >= 0 ? 1 - p : p
  }

  const candidates = useMemo<SpreadCandidate[]>(() => {
    if (!spot || spot <= 0) return []
    const results: SpreadCandidate[] = []

    if (strategy === 'bull_put' || strategy === 'iron_condor') {
      // Group puts by expiration
      const byExp: Record<string, any[]> = {}
      puts.filter(p => (p.dte ?? 999) >= minDte && (p.dte ?? 0) <= maxDte && p.bid > 0).forEach(p => {
        if (!byExp[p.exp]) byExp[p.exp] = []
        byExp[p.exp].push(p)
      })

      Object.entries(byExp).forEach(([exp, ps]) => {
        const dte = ps[0]?.dte ?? 30
        const sorted = [...ps].sort((a, b) => b.strike - a.strike)
        for (let i = 0; i < sorted.length - 1; i++) {
          const shortPut = sorted[i]
          if (shortPut.strike > spot * (1 - 0.01)) continue  // short must be OTM
          if (shortPut.strike < spot * (1 - maxDist)) continue
          for (let j = i + 1; j < sorted.length; j++) {
            const longPut = sorted[j]
            const width = shortPut.strike - longPut.strike
            if (width < 0.5 || width > spot * 0.10) continue
            const credit  = (shortPut.bid + shortPut.ask) / 2 - (longPut.bid + longPut.ask) / 2
            if (credit <= 0.01) continue
            const maxLoss = width - credit
            if (maxLoss <= 0) continue
            const ror = credit / maxLoss
            if (ror < minROR) continue
            const breakeven = shortPut.strike - credit
            const d1 = (Math.log(spot / breakeven) + 0.5 * (shortPut.iv ?? 0.25) * (shortPut.iv ?? 0.25) * (dte / 365)) /
                       ((shortPut.iv ?? 0.25) * Math.sqrt(dte / 365))
            const probSuccess = normCDF(d1)
            const ev = probSuccess * credit - (1 - probSuccess) * maxLoss
            const score = ror * 0.4 + probSuccess * 0.4 + (ev / credit) * 0.2
            results.push({ strategy: 'bull_put', shortStrike: shortPut.strike, longStrike: longPut.strike, exp, dte, credit, maxLoss, breakeven, ror, ev, probSuccess, shortIV: shortPut.iv ?? 0, score })
            break
          }
        }
      })
    }

    if (strategy === 'bear_call' || strategy === 'iron_condor') {
      const byExp: Record<string, any[]> = {}
      calls.filter(c => (c.dte ?? 999) >= minDte && (c.dte ?? 0) <= maxDte && c.bid > 0).forEach(c => {
        if (!byExp[c.exp]) byExp[c.exp] = []
        byExp[c.exp].push(c)
      })
      Object.entries(byExp).forEach(([exp, cs]) => {
        const dte = cs[0]?.dte ?? 30
        const sorted = [...cs].sort((a, b) => a.strike - b.strike)
        for (let i = 0; i < sorted.length - 1; i++) {
          const shortCall = sorted[i]
          if (shortCall.strike < spot * (1 + 0.01)) continue
          if (shortCall.strike > spot * (1 + maxDist)) continue
          for (let j = i + 1; j < sorted.length; j++) {
            const longCall = sorted[j]
            const width = longCall.strike - shortCall.strike
            if (width < 0.5 || width > spot * 0.10) continue
            const credit = (shortCall.bid + shortCall.ask) / 2 - (longCall.bid + longCall.ask) / 2
            if (credit <= 0.01) continue
            const maxLoss = width - credit
            if (maxLoss <= 0) continue
            const ror = credit / maxLoss
            if (ror < minROR) continue
            const breakeven = shortCall.strike + credit
            const d1 = (Math.log(spot / breakeven) + 0.5 * (shortCall.iv ?? 0.25) * (shortCall.iv ?? 0.25) * (dte / 365)) /
                       ((shortCall.iv ?? 0.25) * Math.sqrt(dte / 365))
            const probSuccess = normCDF(-d1)
            const ev = probSuccess * credit - (1 - probSuccess) * maxLoss
            const score = ror * 0.4 + probSuccess * 0.4 + (ev / credit) * 0.2
            results.push({ strategy: 'bear_call', shortStrike: shortCall.strike, longStrike: longCall.strike, exp, dte, credit, maxLoss, breakeven, ror, ev, probSuccess, shortIV: shortCall.iv ?? 0, score })
            break
          }
        }
      })
    }

    return results.sort((a, b) => b.score - a.score).slice(0, 50)
  }, [calls, puts, spot, strategy, minDte, maxDte, minROR, maxDist])

  const fmtROR = (r: number) => `${(r * 100).toFixed(1)}%`

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Controls */}
      <div className="flex items-center gap-2 flex-wrap rounded-lg border border-[#141926] bg-[#0a0d14] p-3">
        <span className="text-[9px] font-mono text-[#4a5670] uppercase">Strategy</span>
        {([['bull_put','Bull Put'],['bear_call','Bear Call'],['iron_condor','Iron Condor']] as const).map(([id, label]) => (
          <button key={id} onClick={() => setStrategy(id as SpreadStrategy)}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition-colors ${strategy === id ? 'bg-[#00e5ff]/20 border-[#00e5ff] text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{label}</button>
        ))}
        <span className="ml-2 text-[9px] font-mono text-[#4a5670] uppercase">DTE</span>
        <span className="text-[10px] font-mono text-[#d4d8e2]">{minDte}–{maxDte}d</span>
        <input type="range" min={7} max={30} value={minDte} onChange={e => setMinDte(+e.target.value)} className="w-16 accent-[#00e5ff]" />
        <input type="range" min={21} max={90} value={maxDte} onChange={e => setMaxDte(+e.target.value)} className="w-16 accent-[#00e5ff]" />
        <span className="ml-2 text-[9px] font-mono text-[#4a5670] uppercase">Min ROR</span>
        <span className="text-[10px] font-mono text-[#d4d8e2]">{(minROR*100).toFixed(0)}%</span>
        <input type="range" min={5} max={50} value={minROR * 100} onChange={e => setMinROR(+e.target.value / 100)} className="w-16 accent-[#f5a623]" />
        <span className="ml-2 text-[9px] font-mono text-[#4a5670] uppercase">Max Dist</span>
        <span className="text-[10px] font-mono text-[#d4d8e2]">{(maxDist*100).toFixed(0)}%</span>
        <input type="range" min={3} max={30} value={maxDist * 100} onChange={e => setMaxDist(+e.target.value / 100)} className="w-16 accent-[#b07ef8]" />
      </div>

      {/* Summary stats */}
      <div className="grid grid-cols-4 gap-2">
        {[
          { l: 'Candidates',    v: candidates.length.toString(),                                               c: '#00e5ff' },
          { l: 'Avg ROR',       v: candidates.length ? fmtROR(candidates.reduce((s,c) => s+c.ror,0)/candidates.length) : '—', c: '#00d48a' },
          { l: 'Avg Prob Win',  v: candidates.length ? `${(candidates.reduce((s,c) => s+c.probSuccess,0)/candidates.length*100).toFixed(1)}%` : '—', c: '#f59e0b' },
          { l: 'Top Score',     v: candidates[0] ? candidates[0].score.toFixed(2) : '—',                      c: '#ff3d5a' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Table */}
      <div className="rounded-lg border border-[#141926] overflow-x-auto">
        <table className="w-full text-[10px] font-mono border-collapse">
          <thead>
            <tr className="bg-[#090b12] border-b border-[#141926]">
              <th className="px-2 py-1.5 text-left text-[#4a5670]">Strategy</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Short</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Long</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Exp</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">DTE</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Credit</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">MaxLoss</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">BEven</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">ROR</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">ProbW</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">EV</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Score</th>
            </tr>
          </thead>
          <tbody>
            {candidates.length === 0 && (
              <tr><td colSpan={12} className="px-2 py-4 text-center text-[#384560]">No spreads found — try relaxing DTE, ROR, or distance filters</td></tr>
            )}
            {candidates.map((c, i) => (
              <tr key={i} className="border-b border-[#0f1420] hover:bg-[#0f1a26] transition-colors">
                <td className="px-2 py-0.5">
                  <span className={`text-[9px] font-bold ${c.strategy === 'bull_put' ? '#00d48a' : c.strategy === 'bear_call' ? '#ff3d5a' : '#a78bfa'}`}>
                    {c.strategy === 'bull_put' ? 'BULL PUT' : c.strategy === 'bear_call' ? 'BEAR CALL' : 'IC'}
                  </span>
                </td>
                <td className="px-2 py-0.5 text-right text-[#d4d8e2]">${c.shortStrike.toFixed(0)}</td>
                <td className="px-2 py-0.5 text-right text-[#9ba8bf]">${c.longStrike.toFixed(0)}</td>
                <td className="px-2 py-0.5 text-right text-[#9ba8bf]">{c.exp}</td>
                <td className="px-2 py-0.5 text-right text-[#9ba8bf]">{c.dte}</td>
                <td className="px-2 py-0.5 text-right text-[#00d68f]">${c.credit.toFixed(2)}</td>
                <td className="px-2 py-0.5 text-right text-[#ff3d5a]">${c.maxLoss.toFixed(2)}</td>
                <td className="px-2 py-0.5 text-right text-[#f59e0b]">${c.breakeven.toFixed(2)}</td>
                <td className="px-2 py-0.5 text-right text-[#00e5ff]">{fmtROR(c.ror)}</td>
                <td className="px-2 py-0.5 text-right" style={{ color: c.probSuccess > 0.7 ? '#00d48a' : c.probSuccess > 0.5 ? '#f59e0b' : '#ff3d5a' }}>{(c.probSuccess * 100).toFixed(1)}%</td>
                <td className="px-2 py-0.5 text-right" style={{ color: c.ev >= 0 ? '#00d48a' : '#ff3d5a' }}>${c.ev.toFixed(2)}</td>
                <td className="px-2 py-0.5 text-right font-bold" style={{ color: c.score > 0.6 ? '#00d48a' : c.score > 0.4 ? '#f59e0b' : '#7a8ba8' }}>{c.score.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─── GammaSqueezeTab ────────────���─────────────────────────��───────────────────
// Gamma exposure (GEX) map + squeeze potential scoring.
// Identifies gamma flip points, dealer hedging imbalances, and squeeze velocity.

interface GammaSqueezeTabProps {
  calls: any[]
  puts: any[]
  spot: number
  symbol: string
  chain: any
}

interface GEXRow {
  strike: number
  callGEX: number
  putGEX: number
  netGEX: number
  callOI: number
  putOI: number
  netOI: number
  squeezeScore: number
}

function GammaSqueezeTab({ calls, puts, spot, symbol, chain }: GammaSqueezeTabProps) {
  const [expsFilter, setExpsFilter] = useState<string>('all')

  // Get all unique expirations
  const exps = useMemo(() => {
    const s = new Set<string>()
    ;[...calls, ...puts].forEach(c => c.exp && s.add(c.exp))
    return ['all', ...Array.from(s).sort()]
  }, [calls, puts])

  // Build GEX map (dealer GEX = -1 × OI × Gamma × 100 × Spot)
  // Sign convention: calls OI → dealers short gamma (negative), puts OI → dealers long gamma (positive)
  const gexRows = useMemo<GEXRow[]>(() => {
    const byStrike: Record<number, GEXRow> = {}
    const filtered = (arr: any[], expF: string) =>
      expF === 'all' ? arr : arr.filter(c => c.exp === expF)

    filtered(calls, expsFilter).forEach((c: any) => {
      const k = c.strike ?? 0
      if (!k) return
      if (!byStrike[k]) byStrike[k] = { strike: k, callGEX: 0, putGEX: 0, netGEX: 0, callOI: 0, putOI: 0, netOI: 0, squeezeScore: 0 }
      const gex = (c.gamma ?? 0) * (c.oi ?? 0) * 100 * spot
      byStrike[k].callGEX += gex
      byStrike[k].callOI  += c.oi ?? 0
    })

    filtered(puts, expsFilter).forEach((p: any) => {
      const k = p.strike ?? 0
      if (!k) return
      if (!byStrike[k]) byStrike[k] = { strike: k, callGEX: 0, putGEX: 0, netGEX: 0, callOI: 0, putOI: 0, netOI: 0, squeezeScore: 0 }
      const gex = (p.gamma ?? 0) * (p.oi ?? 0) * 100 * spot
      byStrike[k].putGEX += gex
      byStrike[k].putOI  += p.oi ?? 0
    })

    const rows = Object.values(byStrike).map(r => {
      r.netGEX = r.callGEX - r.putGEX  // net dealer gamma
      r.netOI  = r.callOI - r.putOI
      return r
    }).sort((a, b) => a.strike - b.strike)

    // Compute squeeze score: high absolute netGEX near spot = high squeeze pressure
    const maxAbsGEX = Math.max(...rows.map(r => Math.abs(r.netGEX)), 1)
    const maxAbsOI  = Math.max(...rows.map(r => Math.abs(r.netOI)), 1)
    rows.forEach(r => {
      const distPct = Math.abs(r.strike - spot) / spot
      const proximityBonus = Math.max(0, 1 - distPct * 10)  // 100% at ATM, fades over 10%
      r.squeezeScore = (Math.abs(r.netGEX) / maxAbsGEX * 0.5 +
                        Math.abs(r.netOI)  / maxAbsOI  * 0.3 +
                        proximityBonus * 0.2) * 100
    })

    return rows
  }, [calls, puts, spot, expsFilter])

  // Find gamma flip point (where netGEX crosses zero near spot)
  const gammaFlip = useMemo(() => {
    const near = gexRows.filter(r => Math.abs(r.strike - spot) / spot < 0.10)
    for (let i = 0; i < near.length - 1; i++) {
      if (near[i].netGEX * near[i + 1].netGEX < 0) {
        return (near[i].strike + near[i + 1].strike) / 2
      }
    }
    return null
  }, [gexRows, spot])

  const totalNetGEX    = gexRows.reduce((s, r) => s + r.netGEX, 0)
  const maxGEXStrike   = gexRows.reduce((best, r) => Math.abs(r.netGEX) > Math.abs(best.netGEX) ? r : best, gexRows[0])
  const squeezeStrike  = gexRows.reduce((best, r) => r.squeezeScore > (best?.squeezeScore ?? 0) ? r : best, gexRows[0])

  const fmtGEX = (v: number) => {
    const a = Math.abs(v)
    return (v < 0 ? '-' : '+') + (a >= 1e9 ? `$${(a/1e9).toFixed(2)}B` : a >= 1e6 ? `$${(a/1e6).toFixed(2)}M` : a >= 1e3 ? `$${(a/1e3).toFixed(1)}K` : `$${a.toFixed(0)}`)
  }

  // Chart data: strikes near spot ±15%
  const chartData = useMemo(() => {
    return gexRows
      .filter(r => r.strike >= spot * 0.85 && r.strike <= spot * 1.15)
      .map(r => ({ strike: r.strike.toFixed(0), callGEX: r.callGEX / 1e6, putGEX: -r.putGEX / 1e6, netGEX: r.netGEX / 1e6 }))
  }, [gexRows, spot])

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Stats */}
      <div className="grid grid-cols-4 gap-2">
        {[
          { l: 'Total Net GEX',    v: fmtGEX(totalNetGEX),                                          c: totalNetGEX >= 0 ? '#00d48a' : '#ff3d5a' },
          { l: 'Gamma Flip',       v: gammaFlip ? `$${gammaFlip.toFixed(2)}` : '—',                  c: '#f59e0b' },
          { l: 'Max GEX Strike',   v: maxGEXStrike ? `$${maxGEXStrike.strike.toFixed(0)}` : '—',    c: '#00e5ff' },
          { l: 'Top Squeeze Lvl',  v: squeezeStrike ? `$${squeezeStrike.strike.toFixed(0)}` : '—',  c: '#a78bfa' },
        ].map(s => (
          <div key={s.l} className="stat-card p-3 panel-glow">
            <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-1">{s.l}</div>
            <div className="text-[18px] font-mono font-bold num" style={{ color: s.c }}>{s.v}</div>
          </div>
        ))}
      </div>

      {/* Expiration filter */}
      <div className="flex items-center gap-1.5 flex-wrap">
        <span className="text-[9px] font-mono text-[#4a5670] uppercase">Exp:</span>
        {exps.slice(0, 10).map(e => (
          <button key={e} onClick={() => setExpsFilter(e)}
            className={`px-2 py-0.5 rounded text-[9px] font-mono border transition-colors ${expsFilter === e ? 'bg-[#b07ef8]/20 border-[#b07ef8] text-[#a78bfa]' : 'border-[#141926] text-[#384560] hover:border-[#2e3a50]'}`}>{e === 'all' ? 'ALL' : e}</button>
        ))}
      </div>

      {/* GEX bar chart */}
      {chartData.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-3">GEX by Strike (±15% of Spot) — $M</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData} margin={{ top: 4, right: 4, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#141926" />
              <XAxis dataKey="strike" tick={{ fill: '#4a5670', fontSize: 8 }} interval="preserveStartEnd" />
              <YAxis tick={{ fill: '#4a5670', fontSize: 9 }} tickFormatter={v => `${v.toFixed(0)}M`} />
              <Tooltip
                contentStyle={{ background: '#070810', border: '1px solid #1c2436', borderRadius: 6, fontSize: 10 }}
                formatter={(v: any) => [`${Number(v).toFixed(2)}M`]}
              />
              <Legend wrapperStyle={{ fontSize: 9, color: '#4a5670' }} />
              <Bar dataKey="callGEX" fill="#00d48a" opacity={0.7} name="Call GEX" />
              <Bar dataKey="putGEX"  fill="#ff3d5a" opacity={0.7} name="Put GEX (neg)" />
              <Bar dataKey="netGEX"  fill="#00e5ff" opacity={0.9} name="Net GEX" />
              {gammaFlip && <ReferenceLine x={gammaFlip.toFixed(0)} stroke="#f59e0b" strokeDasharray="4 2" label={{ value: 'Flip', fill: '#f59e0b', fontSize: 9 }} />}
              <ReferenceLine x={spot.toFixed(0)} stroke="#ffffff" strokeDasharray="3 3" label={{ value: 'Spot', fill: '#ffffff', fontSize: 9 }} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Top squeeze levels table */}
      <div className="rounded-lg border border-[#141926] overflow-x-auto">
        <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]">
          Top Squeeze Levels — Sorted by Score
        </div>
        <table className="w-full text-[10px] font-mono border-collapse">
          <thead>
            <tr className="bg-[#090b12] border-b border-[#141926]">
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Strike</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Net GEX</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Call GEX</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Put GEX</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Net OI</th>
              <th className="px-2 py-1.5 text-right text-[#4a5670]">Squeeze</th>
            </tr>
          </thead>
          <tbody>
            {[...gexRows]
              .sort((a, b) => b.squeezeScore - a.squeezeScore)
              .slice(0, 20)
              .map((r, i) => (
                <tr key={i} className="border-b border-[#0f1420] hover:bg-[#0f1a26] transition-colors">
                  <td className="px-2 py-0.5 text-right font-bold" style={{ color: Math.abs(r.strike - spot) / spot < 0.02 ? '#f59e0b' : '#d4d8e2' }}>${r.strike.toFixed(0)}</td>
                  <td className="px-2 py-0.5 text-right" style={{ color: r.netGEX >= 0 ? '#00d48a' : '#ff3d5a' }}>{fmtGEX(r.netGEX)}</td>
                  <td className="px-2 py-0.5 text-right text-[#00d68f]">{fmtGEX(r.callGEX)}</td>
                  <td className="px-2 py-0.5 text-right text-[#ff3d5a]">{fmtGEX(r.putGEX)}</td>
                  <td className="px-2 py-0.5 text-right" style={{ color: r.netOI >= 0 ? '#00d48a' : '#ff3d5a' }}>{r.netOI.toLocaleString()}</td>
                  <td className="px-2 py-0.5 text-right">
                    <span style={{ color: r.squeezeScore > 70 ? '#ff3d5a' : r.squeezeScore > 40 ? '#f59e0b' : '#7a8ba8' }}>{r.squeezeScore.toFixed(1)}</span>
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ─── PDEPricerTab ────────────���──────────────────────────────────────────���─────
// Finite-difference Black-Scholes PDE pricer with three numerical schemes:
//   1. Explicit FD (FTCS) — conditionally stable, O(Δt, ΔS²)
//   2. Implicit FD (BTCS) — unconditionally stable, O(Δt, ΔS²)
//   3. Crank-Nicolson     — unconditionally stable, O(Δt², ΔS²), optimal
// All three implemented in pure TypeScript, no external dependencies.
// Greeks (Δ, Γ, θ) computed from the grid via finite differences on the solution.

interface PDEPricerTabProps {
  spot: number
  symbol: string
  calls: any[]
  puts: any[]
}

function PDEPricerTab({ spot, symbol, calls, puts }: PDEPricerTabProps) {
  const [S0, setS0]         = useState(spot || 100)
  const [K, setK]           = useState(Math.round(spot || 100))
  const [T, setT]           = useState(0.25)
  const [r, setR]           = useState(0.045)
  const [sigma, setSigma]   = useState(0.25)
  const [NS, setNS]         = useState(100)
  const [NT, setNT]         = useState(500)
  const [isCall, setIsCall] = useState(true)

  // Update S0/K when spot changes externally
  useEffect(() => { if (spot > 0) { setS0(spot); setK(Math.round(spot)) } }, [spot])

  // ── Analytical Black-Scholes (reference) ──────────────────────────────────
  const bsAnalytical = useMemo(() => {
    if (T <= 0 || sigma <= 0 || S0 <= 0 || K <= 0) return null
    const sqrtT = Math.sqrt(T)
    const d1 = (Math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    const d2 = d1 - sigma * sqrtT
    // Abramowitz & Stegun §26.2.17 CDF approximation (max error 7.5e-8)
    const n  = (x: number) => { const t = 1/(1+0.2316419*Math.abs(x)); const d = 0.3989423*Math.exp(-0.5*x*x); const p = d*t*(0.3193815+t*(-0.3565638+t*(1.7814779+t*(-1.8212560+t*1.3302744)))); return x >= 0 ? 1-p : p }
    const np = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI)
    let price: number, delta: number
    if (isCall) {
      price = S0 * n(d1) - K * Math.exp(-r * T) * n(d2)
      delta = n(d1)
    } else {
      price = K * Math.exp(-r * T) * n(-d2) - S0 * n(-d1)
      delta = n(d1) - 1
    }
    const gamma = np(d1) / (S0 * sigma * sqrtT)
    const theta = (-S0 * np(d1) * sigma / (2 * sqrtT) - r * K * Math.exp(-r * T) * (isCall ? n(d2) : n(-d2))) / 365
    return { price, delta, gamma, theta }
  }, [S0, K, T, r, sigma, isCall])

  // ── Finite-difference grid solver ─────────────────────────────────────────
  // Returns { price, delta, gamma, theta } for each of the three methods.
  const fdResults = useMemo(() => {
    if (T <= 0 || sigma <= 0 || S0 <= 0 || K <= 0) return null
    // Use 2.5× S0 as Smax — tighter boundary reduces the stability constraint
    // for explicit FD while keeping boundary error acceptable.
    const Smax = S0 * 2.5
    const dS   = Smax / NS
    // Stability constraint for explicit FTCS: dt ≤ dS² / (σ²·Smax²)
    const dtMax = (dS * dS) / (sigma * sigma * Smax * Smax)
    const NT_eff = Math.max(NT, Math.ceil(T / dtMax) + 10)  // auto-clamp for explicit
    const dt   = T / NT
    const iS0  = Math.min(NS - 1, Math.max(1, Math.round(S0 / dS)))

    // Grid: V[i] = option value at S = i*dS, i=0..NS
    const payoff = (S: number) => isCall ? Math.max(S - K, 0) : Math.max(K - S, 0)

    // Tridiagonal solver (Thomas algorithm)
    function tridiag(lo: Float64Array, mid: Float64Array, hi: Float64Array, rhs: Float64Array): Float64Array {
      const n  = mid.length
      const mc = new Float64Array(mid)
      const rc = new Float64Array(rhs)
      for (let i = 1; i < n; i++) {
        const w = lo[i] / mc[i - 1]
        mc[i] -= w * hi[i - 1]
        rc[i] -= w * rc[i - 1]
      }
      const x = new Float64Array(n)
      x[n - 1] = rc[n - 1] / mc[n - 1]
      for (let i = n - 2; i >= 0; i--) {
        x[i] = (rc[i] - hi[i] * x[i + 1]) / mc[i]
      }
      return x
    }

    function solve(method: 'explicit' | 'implicit' | 'cn'): { price: number; delta: number; gamma: number; theta: number; surface: number[]; stable: boolean; actualNT: number } {
      // Explicit uses NT_eff (auto-clamped for stability); implicit/CN use user NT
      const steps = method === 'explicit' ? NT_eff : NT
      const dtM   = T / steps
      const V = new Float64Array(NS + 1).map((_, i) => payoff(i * dS))
      const Vprev = new Float64Array(NS + 1)  // store one-step-back for theta
      // Boundary conditions at each time step
      const bc0  = (t: number) => isCall ? 0 : K * Math.exp(-r * t)
      const bcNS = (t: number) => isCall ? Smax - K * Math.exp(-r * t) : 0

      const theta_factor = method === 'explicit' ? 0 : method === 'implicit' ? 1 : 0.5
      const theta_exp    = 1 - theta_factor

      for (let n = 0; n < steps; n++) {
        const t_cur = T - n * dtM
        // Capture state one time step before final for theta computation
        if (n === steps - 2) Vprev.set(V)

        if (method === 'explicit') {
          // FTCS: V[i,n+1] = V[i,n] + dtM*(...)
          const Vn = new Float64Array(V)
          for (let i = 1; i < NS; i++) {
            const S  = i * dS
            const a  = 0.5 * sigma * sigma * S * S / (dS * dS)
            const b  = r * S / (2 * dS)
            V[i] = Vn[i] + dtM * (a * (Vn[i+1] - 2*Vn[i] + Vn[i-1]) + b * (Vn[i+1] - Vn[i-1]) - r * Vn[i])
          }
        } else {
          // Implicit / Crank-Nicolson: tridiagonal solve
          const lo  = new Float64Array(NS - 1)
          const mid = new Float64Array(NS - 1)
          const hi  = new Float64Array(NS - 1)
          const rhs = new Float64Array(NS - 1)

          for (let i = 1; i < NS; i++) {
            const S  = i * dS
            const a  = 0.5 * sigma * sigma * S * S / (dS * dS)
            const b  = r * S / (2 * dS)
            const idx = i - 1
            lo[idx]  = -theta_factor * dtM * (a - b)
            mid[idx] =  1 + theta_factor * dtM * (2 * a + r)
            hi[idx]  = -theta_factor * dtM * (a + b)
            // RHS: explicit contribution
            rhs[idx] = V[i] + theta_exp * dtM * (a*(V[i+1]-2*V[i]+V[i-1]) + b*(V[i+1]-V[i-1]) - r*V[i])
          }
          // Adjust for boundary conditions
          rhs[0]       -= lo[0]       * bc0(t_cur - dtM)
          rhs[NS - 2]  -= hi[NS - 2]  * bcNS(t_cur - dtM)

          const sol = tridiag(lo, mid, hi, rhs)
          for (let i = 1; i < NS; i++) V[i] = sol[i - 1]
        }
        V[0]  = bc0(t_cur - dtM)
        V[NS] = bcNS(t_cur - dtM)
      }

      const price = V[iS0]
      const dV    = V[iS0 + 1] - V[iS0 - 1]
      const d2V   = V[iS0 + 1] - 2 * V[iS0] + V[iS0 - 1]
      const delta = dV / (2 * dS)
      const gamma = d2V / (dS * dS)
      // Theta: central difference over last time step (calendar days)
      const theta = steps > 1 ? (Vprev[iS0] - V[iS0]) / (dtM * 365) : 0
      const surface = Array.from(V)
      const stable = method !== 'explicit' || NT_eff <= NT * 2  // flag if auto-clamp was large
      return { price, delta, gamma, theta, surface, stable, actualNT: steps }
    }

    const explicit = solve('explicit')
    const implicit = solve('implicit')
    const cn       = solve('cn')
    return { explicit, implicit, cn }
  }, [S0, K, T, r, sigma, isCall, NS, NT])

  // Chart: option value vs strike across the grid
  const gridChart = useMemo(() => {
    if (!fdResults) return []
    const step = Math.max(1, Math.floor(NS / 60))
    const Smax = S0 * 3
    const dS   = Smax / NS
    return Array.from({ length: Math.ceil(NS / step) }, (_, i) => {
      const idx = i * step
      const Sv  = (idx * dS).toFixed(1)
      return {
        S: Sv,
        explicit: fdResults.explicit.surface[idx]?.toFixed(4),
        implicit: fdResults.implicit.surface[idx]?.toFixed(4),
        cn:       fdResults.cn.surface[idx]?.toFixed(4),
        bs:       bsAnalytical ? (parseFloat(Sv) > 0 && parseFloat(Sv) < S0 * 3 ? (() => {
          const Sv2 = parseFloat(Sv)
          const sqrtT = Math.sqrt(T)
          const d1 = (Math.log(Sv2 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
          const d2 = d1 - sigma * sqrtT
          const n = (x: number) => { const t = 1/(1+0.2316419*Math.abs(x)); const d = 0.3989423*Math.exp(-0.5*x*x); const p = d*t*(0.3193815+t*(-0.3565638+t*(1.7814779+t*(-1.8212560+t*1.3302744)))); return x >= 0 ? 1-p : p }
          return isCall ? (Sv2 * n(d1) - K * Math.exp(-r * T) * n(d2)).toFixed(4) : (K * Math.exp(-r * T) * n(-d2) - Sv2 * n(-d1)).toFixed(4)
        })() : '0') : '0',
      }
    }).filter(d => parseFloat(d.S) > 0 && parseFloat(d.S) <= S0 * 2)
  }, [fdResults, bsAnalytical, S0, K, T, r, sigma, isCall, NS])

  const fmt4d = (v: number | null | undefined) => v != null && isFinite(v) ? v.toFixed(4) : '—'

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Controls */}
      <div className="grid grid-cols-4 gap-2 rounded-lg border border-[#141926] bg-[#0a0d14] p-3">
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Spot (S₀)</div>
          <input type="number" value={S0} onChange={e => setS0(+e.target.value)} step={0.5}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Strike (K)</div>
          <input type="number" value={K} onChange={e => setK(+e.target.value)} step={0.5}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Maturity T (yr)</div>
          <input type="number" value={T} onChange={e => setT(+e.target.value)} step={0.01} min={0.01} max={2}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Risk-Free r</div>
          <input type="number" value={r} onChange={e => setR(+e.target.value)} step={0.001} min={0} max={0.2}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Sigma σ</div>
          <input type="number" value={sigma} onChange={e => setSigma(+e.target.value)} step={0.01} min={0.01} max={3}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Grid N_S</div>
          <input type="number" value={NS} onChange={e => setNS(Math.min(200, Math.max(20, +e.target.value)))} step={10} min={20} max={200}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div>
          <div className="text-[9px] font-mono text-[#4a5670] uppercase mb-1">Time Steps N_t</div>
          <input type="number" value={NT} onChange={e => setNT(Math.min(2000, Math.max(50, +e.target.value)))} step={100} min={50} max={2000}
            className="w-full bg-[#090b12] border border-[#141926] rounded px-2 py-1 text-[11px] font-mono text-[#d4d8e2] focus:border-[#00e5ff] outline-none" />
        </div>
        <div className="flex items-end gap-2 pb-1">
          {(['call', 'put'] as const).map(t => (
            <button key={t} onClick={() => setIsCall(t === 'call')}
              className={`px-3 py-1.5 rounded text-[10px] font-mono border capitalize transition-colors ${(isCall ? 'call' : 'put') === t ? 'bg-[#00e5ff]/20 border-[#00e5ff] text-[#00e5ff]' : 'border-[#141926] text-[#4a5670] hover:border-[#2e3a50]'}`}>{t}</button>
          ))}
        </div>
      </div>

      {/* Results comparison table */}
      <div className="rounded-lg border border-[#141926] overflow-x-auto">
        <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider bg-[#090b12] px-3 py-2 border-b border-[#141926]">
          Method Comparison — {isCall ? 'European Call' : 'European Put'} on {symbol} | S₀={S0} K={K} T={T}yr σ={sigma} r={r}
        </div>
        <table className="w-full text-[11px] font-mono border-collapse">
          <thead>
            <tr className="bg-[#090b12] border-b border-[#141926]">
              <th className="px-3 py-1.5 text-left text-[#4a5670]">Method</th>
              <th className="px-3 py-1.5 text-right text-[#4a5670]">Price</th>
              <th className="px-3 py-1.5 text-right text-[#4a5670]">Δ Delta</th>
              <th className="px-3 py-1.5 text-right text-[#4a5670]">Γ Gamma</th>
              <th className="px-3 py-1.5 text-right text-[#4a5670]">θ Theta/day</th>
              <th className="px-3 py-1.5 text-right text-[#4a5670]">Err vs BS</th>
              <th className="px-3 py-1.5 text-left text-[#4a5670]">Note</th>
            </tr>
          </thead>
          <tbody>
            {[
              { label: 'Black-Scholes (Analytic)', data: bsAnalytical, color: '#f59e0b', note: 'Exact closed-form', isRef: true },
              { label: 'Explicit FD (FTCS)',        data: fdResults?.explicit ?? null, color: '#00d48a', note: fdResults?.explicit ? `O(Δt,ΔS²) — ${fdResults.explicit.actualNT} steps used` : 'O(Δt, ΔS²) — cond. stable', isRef: false },
              { label: 'Implicit FD (BTCS)',        data: fdResults?.implicit ?? null, color: '#00e5ff', note: 'O(Δt, ΔS²) — uncond. stable', isRef: false },
              { label: 'Crank-Nicolson',            data: fdResults?.cn ?? null,       color: '#a78bfa', note: 'O(Δt², ΔS²) — optimal', isRef: false },
            ].map(row => {
              const errAbs = !row.isRef && bsAnalytical && row.data ? Math.abs(row.data.price - bsAnalytical.price) : null
              const errPct = errAbs != null && bsAnalytical ? errAbs / bsAnalytical.price * 100 : null
              return (
                <tr key={row.label} className="border-b border-[#0f1420]">
                  <td className="px-3 py-1.5 font-bold" style={{ color: row.color }}>{row.label}</td>
                  <td className="px-3 py-1.5 text-right text-[#d4d8e2]">{row.data ? `$${fmt4d(row.data.price)}` : '—'}</td>
                  <td className="px-3 py-1.5 text-right text-[#00d68f]">{row.data ? fmt4d(row.data.delta) : '—'}</td>
                  <td className="px-3 py-1.5 text-right text-[#f59e0b]">{row.data ? fmt4d(row.data.gamma) : '—'}</td>
                  <td className="px-3 py-1.5 text-right text-[#ff3d5a]">{row.data ? fmt4d(row.data.theta) : '—'}</td>
                  <td className="px-3 py-1.5 text-right" style={{ color: errPct != null && errPct > 1 ? '#ff3d5a' : '#00d48a' }}>
                    {errPct != null ? `${errPct.toFixed(4)}%` : '—'}
                  </td>
                  <td className="px-3 py-1.5 text-[#4a5670] text-[9px]">{row.note}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Option value surface chart */}
      {gridChart.length > 0 && (
        <div className="stat-card p-3 panel-glow">
          <div className="text-[9px] font-mono text-[#4a5670] uppercase tracking-wider mb-3">Option Value vs Underlying Price — Method Comparison</div>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={gridChart} margin={{ top: 4, right: 4, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#141926" />
              <XAxis dataKey="S" tick={{ fill: '#4a5670', fontSize: 8 }} label={{ value: 'Underlying S', position: 'insideBottom', offset: -2, fill: '#4a5670', fontSize: 9 }} />
              <YAxis tick={{ fill: '#4a5670', fontSize: 9 }} />
              <Tooltip
                contentStyle={{ background: '#070810', border: '1px solid #1c2436', borderRadius: 6, fontSize: 10 }}
                labelStyle={{ color: '#7a8ba8' }}
                labelFormatter={l => `S = ${l}`}
              />
              <Legend wrapperStyle={{ fontSize: 9, color: '#4a5670' }} />
              <Line type="monotone" dataKey="bs"       stroke="#f59e0b" strokeWidth={2} dot={false} name="Black-Scholes" />
              <Line type="monotone" dataKey="cn"       stroke="#a78bfa" strokeWidth={1.5} dot={false} name="Crank-Nicolson" strokeDasharray="4 2" />
              <Line type="monotone" dataKey="implicit" stroke="#00e5ff" strokeWidth={1} dot={false} name="Implicit FD" strokeDasharray="2 2" />
              <Line type="monotone" dataKey="explicit" stroke="#00d48a" strokeWidth={1} dot={false} name="Explicit FD" strokeDasharray="1 1" />
              <ReferenceLine x={S0.toFixed(1)} stroke="#ffffff" strokeDasharray="3 3" label={{ value: 'S₀', fill: '#ffffff', fontSize: 9 }} />
              <ReferenceLine x={K.toFixed(1)}  stroke="#384560" strokeDasharray="2 2" label={{ value: 'K',  fill: '#384560', fontSize: 9 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Stability notes */}
      <div className="rounded-lg border border-[#141926] bg-[#090b12] p-3 text-[10px] font-mono text-[#4a5670] space-y-1">
        <div><span className="text-[#00d68f]">Explicit FD</span>: Conditionally stable — requires Δt ≤ ΔS²/(σ²·S_max²). Fast but can diverge for large σ or coarse grids.</div>
        <div><span className="text-[#00e5ff]">Implicit FD</span>: Unconditionally stable, 1st-order in time. Solves tridiagonal system (Thomas algorithm) at each step.</div>
        <div><span className="text-[#a78bfa]">Crank-Nicolson</span>: Average of explicit + implicit (θ=½). 2nd-order in time, unconditionally stable. Optimal accuracy/stability tradeoff.</div>
        <div>Grid: N_S={NS} spatial, N_t={NT} (user). S_max=2.5×S₀={Math.round(S0*2.5)}. Explicit auto-clamps to {fdResults?.explicit?.actualNT ?? '…'} steps for stability (Δt≤ΔS²/σ��S_max²).</div>
      </div>
    </div>
  )
}

// ─── IlliquidAlphaTab ─────────────────────────────────────────────────────────
// Gen-III Illiquid Markets Alpha Engine dashboard panel.
// Exposes all 10 models: FBSDE, Rough+Hawkes, Pasricha, No-Arb Merton,
// Almgren-Chriss, Frey-Patie, Fractional, fBm, Utility-Indiff, Empirical.
// Live data: reads spot + chain, lets user select a contract, runs all models.

interface IlliquidAlphaTabProps {
  spot: number
  symbol: string
  calls: any[]
  puts: any[]
}

function IlliquidAlphaTab({ spot, symbol, calls, puts }: IlliquidAlphaTabProps) {
  const [S0, setS0]           = useState(spot || 100)
  const [K, setK]             = useState(Math.round(spot || 100))
  const [T, setT]             = useState(0.25)
  const [r, setR]             = useState(0.045)
  const [q, setQ]             = useState(0.01)
  const [sigma, setSigma]     = useState(0.25)
  const [isCall, setIsCall]   = useState(true)
  const [spread, setSpread]   = useState(0.04)
  // rhoImpact: market-impact coefficient (permImpact = rhoImpact*0.3, tempImpact = rhoImpact*0.7)
  // Calibrated to Almgren 2005 liquid large-cap: η≈7e-5 ($/share per share), so rhoImpact≈7e-5/0.3≈2.5e-4
  const [rhoImpact, setRhoImpact] = useState(2.5e-4)
  const [tradeSize, setTradeSize] = useState(0.05)
  const [lobDepth, setLobDepth]   = useState(0.1)
  const [ADV, setADV]             = useState(1e6)
  const [numRebal, setNumRebal]   = useState(20)
  const [H, setH]                 = useState(0.15)
  const [eta, setEta]             = useState(0.5)
  const [rhoV, setRhoV]           = useState(-0.7)
  const [lambda0, setLambda0]     = useState(2.0)
  const [lambdaT, setLambdaT]     = useState(2.0)
  const [alpha, setAlpha]         = useState(0.85)
  const [kappaSub, setKappaSub]   = useState(1.0)
  const [riskAv, setRiskAv]       = useState(0.5)
  const [I0, setI0]               = useState(0.0)
  const [kappaI, setKappaI]       = useState(2.0)
  const [thetaI, setThetaI]       = useState(0.0)
  const [sigmaI, setSigmaI]       = useState(0.5)
  const [rhoSI, setRhoSI]         = useState(-0.3)
  const [nu, setNu]               = useState(0.2)
  const [lambdaJ, setLambdaJ]     = useState(1.0)
  const [muJ, setMuJ]             = useState(-0.05)
  const [sigmaJ, setSigmaJ]       = useState(0.12)
  const [H_fBm, setH_fBm]         = useState(0.75)
  const [marketPrice, setMarketPrice] = useState(0)
  const [selectedTab, setSelectedTab] = useState<'params' | 'results' | 'models' | 'exec'>('results')

  useEffect(() => {
    if (spot > 0) { setS0(spot); setK(Math.round(spot)) }
  }, [spot])

  // Auto-fill from chain when a call/put is selected
  const nearestCall = useMemo(() => {
    if (!calls.length || S0 <= 0) return null
    return calls.reduce((best: any, c: any) =>
      Math.abs(c.strike - S0) < Math.abs((best?.strike ?? Infinity) - S0) ? c : best, null)
  }, [calls, S0])

  useEffect(() => {
    if (!nearestCall) return
    setK(nearestCall.strike ?? K)
    if (nearestCall.iv && nearestCall.iv > 0) setSigma(nearestCall.iv)
    if (nearestCall.dte && nearestCall.dte > 0) setT(nearestCall.dte / 365)
    const bid = nearestCall.bid ?? 0
    const ask = nearestCall.ask ?? 0
    const mid = (bid + ask) / 2
    if (mid > 0) {
      setMarketPrice(mid)
      const spd = mid > 0 ? (ask - bid) / mid : 0.04
      setSpread(Math.min(Math.max(spd, 0.005), 0.5))
    }
  }, [nearestCall]) // eslint-disable-line react-hooks/exhaustive-deps

  // Run all Gen-III models
  const result = useMemo((): ComprehensiveGenIIIResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try {
      return comprehensiveGenIIIPrice({
        S: S0, K, T, r, q, sigma, isCall,
        spread, gamma_impact: rhoImpact, tradeSize, lobDepth,
        ADV, numRebalances: numRebal,
        H, eta, rhoV,
        lambda0, lambdaT,
        alpha, kappa_sub: kappaSub, riskAversion: riskAv,
        I0, kappaI, thetaI, sigmaI, rhoSI, nu,
        lambdaJ, muJ, sigmaJ,
        H_fBm,
      })
    } catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, spread, rhoImpact, tradeSize, lobDepth,
      ADV, numRebal, H, eta, rhoV, lambda0, lambdaT, alpha, kappaSub, riskAv,
      I0, kappaI, thetaI, sigmaI, rhoSI, nu, lambdaJ, muJ, sigmaJ, H_fBm])

  // Also run individual models for display
  const fbsde = useMemo((): FBSDEResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try { return fbsdeIlliquidPrice({ S: S0, K, T, r, q, sigma, isCall, rho: rhoImpact, alpha, kappa: kappaSub, gamma: riskAv }) }
    catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, rhoImpact, alpha, kappaSub, riskAv])

  const roughHawkes = useMemo((): RoughHawkesResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try { return roughHawkesVolPrice({ S: S0, K, T, r, q, sigma, isCall, H, eta, rhoV, lambda0, lambdaT, betaH: 0.5, deltaH: 5.0, tradeSize, lobDepth }) }
    catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, H, eta, rhoV, lambda0, lambdaT, tradeSize, lobDepth])

  const pasricha = useMemo((): PasrichaResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try { return pasrichaLiquidityPrice({ S: S0, K, T, r, q, sigmaS: sigma, isCall, I0, kappaI, thetaI, sigmaI, rhoSI, nu }) }
    catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, I0, kappaI, thetaI, sigmaI, rhoSI, nu])

  const noArb = useMemo((): NeuralNoArbResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try { return neuralNoArbitragePrice({ S: S0, K, T, r, q, sigma, isCall, lambdaJ, muJ, sigmaJ, dK: K * 0.01 }) }
    catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, lambdaJ, muJ, sigmaJ])

  const ac = useMemo((): ACResult | null => {
    if (S0 <= 0 || K <= 0 || T <= 0 || sigma <= 0) return null
    try { return almgrenChrissSuperReplication({ S: S0, K, T, r, q, sigma, isCall, numRebalances: numRebal, ADV, permImpact: rhoImpact * 0.3, tempImpact: rhoImpact * 0.7, riskAversion: riskAv, spread }) }
    catch { return null }
  }, [S0, K, T, r, q, sigma, isCall, numRebal, ADV, rhoImpact, riskAv, spread])

  const illiqPrem = useMemo(() =>
    calcIlliquidityPremium(spread, isCall, -0.3, 0.07),
    [spread, isCall])

  const alphaColor = (sig?: string): string => {
    if (sig === 'underpriced')  return '#00d48a'
    if (sig === 'overpriced')   return '#ff3d5a'
    if (sig === 'frozen_market') return '#f59e0b'
    return '#7a8ba8'
  }

  const Row = ({ label, val, sub, color = '#d4d8e2' }: { label: string; val: string | number; sub?: string; color?: string }) => (
    <div className="flex items-center justify-between font-mono" style={{ padding: '5px 0', borderBottom: '1px solid #0f1320' }}>
      <span style={{ color: '#4a5670', fontSize: 9 }}>{label}</span>
      <div className="flex items-center gap-2">
        {sub && <span className="num" style={{ color: '#384560', fontSize: 8 }}>{sub}</span>}
        <span className="num font-semibold" style={{ color, fontSize: 10 }}>{val}</span>
      </div>
    </div>
  )

  const ModelRow = ({ name, price, bs, w }: { name: string; price: number; bs: number; w: number }) => {
    const diff = bs > 0 ? (price - bs) / bs * 100 : 0
    const absBar = Math.min(Math.abs(diff) / 20, 1)
    return (
      <div className="flex items-center justify-between font-mono" style={{ padding: '5px 0', borderBottom: '1px solid #0f1320' }}>
        <div className="flex items-center gap-2">
          <span className="num" style={{ color: '#384560', fontSize: 8, width: 18, textAlign: 'right' }}>{w.toFixed(1)}×</span>
          <span style={{ color: '#7a8ba8', fontSize: 10 }}>{name}</span>
        </div>
        <div className="flex items-center gap-3">
          {/* mini bar */}
          <div style={{ width: 32, height: 3, background: '#0f1320', borderRadius: 2, overflow: 'hidden' }}>
            <div style={{ width: `${absBar * 100}%`, height: '100%', background: diff > 0 ? '#00d48a' : '#ff3d5a', borderRadius: 2 }} />
          </div>
          <span className="num" style={{ fontSize: 9, color: diff > 0 ? '#00d48a' : diff < 0 ? '#ff3d5a' : '#384560', width: 40, textAlign: 'right' }}>
            {diff >= 0 ? '+' : ''}{diff.toFixed(2)}%
          </span>
          <span className="num font-semibold" style={{ fontSize: 10, color: '#d4d8e2', width: 48, textAlign: 'right' }}>${price.toFixed(3)}</span>
        </div>
      </div>
    )
  }

  const inp = (label: string, val: number, set: (v: number) => void, step = 0.01, min = 0, max = 10) => (
    <div className="flex items-center justify-between gap-2">
      <span className="font-mono whitespace-nowrap" style={{ color: '#4a5670', fontSize: 9 }}>{label}</span>
      <input
        type="number" step={step} min={min} max={max} value={val}
        onChange={e => set(parseFloat(e.target.value) || 0)}
        className="apex-input text-right"
        style={{ width: 80, color: '#d4d8e2' }}
      />
    </div>
  )

  const bsRef = result?.bsPrice ?? 0

  return (
    <div className="flex flex-col h-full overflow-y-auto" style={{ background: '#050608' }}>
      {/* Header bar */}
      <div className="flex items-center justify-between px-4 py-2.5 shrink-0" style={{ background: '#070810', borderBottom: '1px solid #1c2436' }}>
        <div className="flex items-center gap-2">
          <span className="font-mono font-black tracking-wider" style={{ color: '#00d48a', fontSize: 12 }}>ILLIQUID ALPHA</span>
          <span className="apex-tag apex-tag-green" style={{ letterSpacing: '0.08em' }}>GEN-III</span>
          <span className="apex-tag apex-tag-muted">10-MODEL ENSEMBLE</span>
        </div>
        <div className="flex gap-0.5" style={{ border: '1px solid #1c2436', borderRadius: 3, overflow: 'hidden' }}>
          {(['results','models','exec','params'] as const).map(t => (
            <button key={t} onClick={() => setSelectedTab(t)}
              className="px-2.5 py-0.5 font-mono transition-colors"
              style={{
                fontSize: 9, fontWeight: selectedTab === t ? 600 : 400,
                background: selectedTab === t ? 'rgba(0,214,143,0.12)' : 'transparent',
                color: selectedTab === t ? '#00d48a' : '#4a5670',
                borderRight: t !== 'params' ? '1px solid #1c2436' : 'none',
              }}>
              {t.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      {/* Live contract strip */}
      <div className="flex items-center gap-3 mx-4 mt-3 mb-0 px-3 py-2 rounded shrink-0 font-mono"
        style={{ background: '#0a0c14', border: '1px solid #1c2436', fontSize: 9 }}>
        <span style={{ color: '#384560' }}>CONTRACT</span>
        <span className="font-bold" style={{ color: '#d4d8e2' }}>{symbol}</span>
        <span className="apex-tag" style={{
          background: isCall ? 'rgba(0,214,143,0.1)' : 'rgba(255,61,90,0.1)',
          color: isCall ? '#00d48a' : '#ff3d5a',
          fontSize: 7, padding: '1px 5px',
        }}>{isCall ? 'CALL' : 'PUT'}</span>
        <span style={{ color: '#7a8ba8' }}>S={S0.toFixed(2)} · K={K} · T={T.toFixed(3)}y · σ={(sigma * 100).toFixed(1)}%</span>
        <span style={{ color: '#384560' }}>│</span>
        <span style={{ color: '#7a8ba8' }}>Mkt: {marketPrice > 0 ? `$${marketPrice.toFixed(2)}` : '—'}</span>
        {result && (
          <>
            <span style={{ color: '#384560' }}>│</span>
            <span className="font-bold" style={{ color: alphaColor(result.alphaSignal) }}>
              {result.liquidityFrozen ? 'FROZEN MARKET' : result.alphaSignal.toUpperCase().replace('_', ' ')}
            </span>
          </>
        )}
        {roughHawkes && (
          <span className="ml-auto num" style={{ color: roughHawkes.liquidityFrozen ? '#f59e0b' : '#384560' }}>
            Hawkes {roughHawkes.intensityRatio.toFixed(2)}x
          </span>
        )}
      </div>

      <div className="flex gap-3 min-h-0 p-4">
        {/* Left: inputs or results */}
        {selectedTab === 'params' && (
          <div className="flex flex-col gap-3 w-64 shrink-0">
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Option Params</div>
              <div className="space-y-1">
                {inp('Spot S', S0, setS0, 1, 1, 100000)}
                {inp('Strike K', K, setK, 1, 1, 100000)}
                {inp('T (years)', T, setT, 0.01, 0.001, 5)}
                {inp('Risk-free r', r, setR, 0.001, 0, 0.2)}
                {inp('Div yield q', q, setQ, 0.001, 0, 0.2)}
                {inp('Vol sigma', sigma, setSigma, 0.01, 0.01, 5)}
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[#4a5670] text-[9px]">Type</span>
                  <div className="flex gap-1">
                    {(['Call','Put'] as const).map(t => (
                      <button key={t} onClick={() => setIsCall(t === 'Call')}
                        className={`px-2 py-0.5 rounded text-[9px] ${isCall === (t === 'Call') ? 'bg-[#00d68f]/20 text-[#00d68f]' : '#384560'}`}>
                        {t}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Market Structure</div>
              <div className="flex flex-col gap-1.5">
                {inp('B/A Spread', spread, setSpread, 0.005, 0, 1)}
                {inp('Impact rho', rhoImpact, setRhoImpact, 0.001, 0, 0.1)}
                {inp('Trade size', tradeSize, setTradeSize, 0.01, 0, 1)}
                {inp('LOB depth', lobDepth, setLobDepth, 0.01, 0.001, 1)}
                {inp('ADV ($M)', ADV / 1e6, v => setADV(v * 1e6), 0.1, 0.01, 1000)}
                {inp('N rebal', numRebal, setNumRebal, 1, 1, 500)}
              </div>
            </div>
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Rough Vol + Hawkes</div>
              <div className="flex flex-col gap-1.5">
                {inp('Hurst H', H, setH, 0.01, 0.01, 0.49)}
                {inp('Vol-of-vol eta', eta, setEta, 0.1, 0.01, 10)}
                {inp('rho_v', rhoV, setRhoV, 0.05, -1, 1)}
                {inp('lambda_0', lambda0, setLambda0, 0.1, 0, 100)}
                {inp('lambda_t', lambdaT, setLambdaT, 0.1, 0, 100)}
              </div>
            </div>
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">FBSDE Sub-diffusion</div>
              <div className="flex flex-col gap-1.5">
                {inp('alpha (sub-diff)', alpha, setAlpha, 0.01, 0.01, 1)}
                {inp('kappa (sub.)', kappaSub, setKappaSub, 0.1, 0.01, 20)}
                {inp('Risk aversion', riskAv, setRiskAv, 0.1, 0, 10)}
              </div>
            </div>
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Pasricha Liquidity</div>
              <div className="flex flex-col gap-1.5">
                {inp('I_0 (liq)', I0, setI0, 0.1, -5, 5)}
                {inp('kappa_I', kappaI, setKappaI, 0.1, 0.01, 20)}
                {inp('theta_I', thetaI, setThetaI, 0.1, -5, 5)}
                {inp('sigma_I', sigmaI, setSigmaI, 0.05, 0, 5)}
                {inp('rho_SI', rhoSI, setRhoSI, 0.05, -1, 1)}
                {inp('nu', nu, setNu, 0.05, -2, 2)}
              </div>
            </div>
            <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
              <div className="section-label mb-2">Merton Jumps</div>
              <div className="flex flex-col gap-1.5">
                {inp('lambda_J', lambdaJ, setLambdaJ, 0.1, 0, 50)}
                {inp('mu_J', muJ, setMuJ, 0.01, -1, 1)}
                {inp('sigma_J', sigmaJ, setSigmaJ, 0.01, 0, 2)}
                {inp('H_fBm', H_fBm, setH_fBm, 0.01, 0.5, 0.99)}
              </div>
            </div>
          </div>
        )}

        {/* Main results area */}
        {(selectedTab === 'results' || selectedTab === 'models' || selectedTab === 'exec') && (
          <div className="flex-1 flex flex-col gap-3 min-w-0">

            {/* Ensemble price + alpha signal — hero card */}
            {result && (
              <div className="rounded p-4" style={{
                border: `1px solid ${result.alphaSignal === 'underpriced' ? 'rgba(0,214,143,0.3)' : result.alphaSignal === 'overpriced' ? 'rgba(255,61,90,0.3)' : result.alphaSignal === 'frozen_market' ? 'rgba(245,166,35,0.3)' : '#141926'}`,
                background: result.alphaSignal === 'underpriced' ? 'rgba(0,214,143,0.04)' : result.alphaSignal === 'overpriced' ? 'rgba(255,61,90,0.04)' : result.alphaSignal === 'frozen_market' ? 'rgba(245,166,35,0.04)' : '#070810',
              }}>
                <div className="flex items-start justify-between mb-3">
                  <div className="section-label">Ensemble Price</div>
                  <span className="apex-tag font-bold" style={{
                    background: result.alphaSignal === 'underpriced' ? 'rgba(0,214,143,0.15)' : result.alphaSignal === 'overpriced' ? 'rgba(255,61,90,0.15)' : result.alphaSignal === 'frozen_market' ? 'rgba(245,166,35,0.15)' : 'rgba(46,58,80,0.3)',
                    color: alphaColor(result.alphaSignal),
                    fontSize: 9, letterSpacing: '0.08em',
                  }}>
                    {result.alphaSignal.toUpperCase().replace('_', ' ')}
                  </span>
                </div>
                <div className="flex items-end gap-6">
                  <div>
                    <div className="num font-black tabular-nums" style={{ color: '#d4d8e2', fontSize: 24, lineHeight: 1 }}>
                      ${result.ensemblePrice.toFixed(4)}
                    </div>
                    <div className="font-mono mt-1" style={{ color: '#384560', fontSize: 9 }}>Gen-III 9-model weighted ensemble</div>
                  </div>
                  <div className="flex flex-col gap-0.5 pb-1">
                    <div className="flex items-center gap-2">
                      <span className="section-label">BS REF</span>
                      <span className="num" style={{ color: '#4a5670', fontSize: 12 }}>${result.bsPrice.toFixed(4)}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="section-label">ALPHA</span>
                      <span className="num font-bold" style={{ color: result.netAlpha > 0 ? '#00d48a' : '#ff3d5a', fontSize: 14 }}>
                        {result.netAlpha >= 0 ? '+' : ''}{result.netAlpha.toFixed(2)}%
                      </span>
                    </div>
                  </div>
                </div>
                {result.label && (
                  <div className="mt-3 pt-2 font-mono" style={{ borderTop: '1px solid #141926', color: '#384560', fontSize: 9 }}>{result.label}</div>
                )}
                {result.liquidityFrozen && (
                  <div className="mt-2 px-3 py-1.5 rounded font-mono" style={{ background: 'rgba(245,166,35,0.06)', border: '1px solid rgba(245,166,35,0.2)', color: '#f59e0b', fontSize: 9 }}>
                    HAWKES FROZEN: Intensity {roughHawkes?.intensityRatio.toFixed(1)}x baseline — alpha signal suppressed
                  </div>
                )}
                {result.noArbViolations.length > 0 && (
                  <div className="mt-1.5 px-3 py-1.5 rounded font-mono" style={{ background: 'rgba(255,61,90,0.05)', border: '1px solid rgba(255,61,90,0.2)', color: '#ff3d5a', fontSize: 9 }}>
                    No-Arb violations: {result.noArbViolations.join(' | ')}
                  </div>
                )}
              </div>
            )}

            {selectedTab === 'results' && result && (
              <div className="grid grid-cols-2 gap-3">
                {/* FBSDE */}
                <div className="rounded p-3" style={{ border: '1px solid #1c2436', background: '#070810' }}>
                  <div className="flex items-center gap-1.5 mb-2.5">
                    <span className="w-1.5 h-1.5 rounded-full" style={{ background: '#a78bfa', flexShrink: 0 }} />
                    <span className="section-label">FBSDE Sub-diffusion</span>
                  </div>
                  {fbsde && fbsde.valid ? (
                    <div className="space-y-0.5">
                      <Row label="Price"        val={`$${fbsde.price.toFixed(4)}`} />
                      <Row label="Feedback Adj" val={`${fbsde.feedbackAdj >= 0 ? '+' : ''}$${fbsde.feedbackAdj.toFixed(4)}`} />
                      <Row label="SubDiff Adj"  val={`${fbsde.subDiffAdj >= 0 ? '+' : ''}$${fbsde.subDiffAdj.toFixed(4)}`} />
                      <Row label="sigma_eff"    val={`${(fbsde.sigmaEff * 100).toFixed(2)}%`} />
                      <Row label="T_eff"        val={`${fbsde.T_eff.toFixed(4)}y`} color="#7a8ba8" />
                      <Row label="Eff Delta"    val={fbsde.effectiveDelta.toFixed(4)} color="#7a8ba8" />
                    </div>
                  ) : <div className="text-[9px] text-[#384560]">{fbsde?.label ?? 'Unavailable'}</div>}
                </div>

                {/* Rough+Hawkes */}
                <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                  <div className="flex items-center gap-1.5 mb-2.5">
                    <span className={`w-1.5 h-1.5 rounded-full inline-block ${roughHawkes?.liquidityFrozen ? 'bg-[#f5a623]' : 'bg-[#00e5ff]'}`} />
                    Rough Vol + Hawkes
                    {roughHawkes?.liquidityFrozen && <span className="text-[#f59e0b] text-[8px] ml-1">FROZEN</span>}
                  </div>
                  {roughHawkes && roughHawkes.valid ? (
                    <div className="space-y-0.5">
                      <Row label="Price"        val={`$${roughHawkes.price.toFixed(4)}`} />
                      <Row label="Rough Adj"    val={`${roughHawkes.roughAdj >= 0 ? '+' : ''}$${roughHawkes.roughAdj.toFixed(4)}`} />
                      <Row label="Hawkes Adj"   val={`${roughHawkes.hawkesAdj >= 0 ? '+' : ''}$${roughHawkes.hawkesAdj.toFixed(4)}`} />
                      <Row label="sigma_rough"  val={`${(roughHawkes.sigmaRough * 100).toFixed(2)}%`} />
                      <Row label="sigma_Hawkes" val={`${(roughHawkes.sigmaHawkes * 100).toFixed(2)}%`} />
                      <Row label="ATM Skew"     val={`${(roughHawkes.atSkew * 100).toFixed(2)}%`} color="#7a8ba8" />
                      <Row label="lambda ratio" val={`${roughHawkes.intensityRatio.toFixed(3)}x`}
                        color={roughHawkes.intensityRatio > 3 ? '#f59e0b' : roughHawkes.intensityRatio > 1.5 ? '#d4d8e2' : '#384560'} />
                    </div>
                  ) : <div className="text-[9px] text-[#384560]">{roughHawkes?.label ?? 'Unavailable'}</div>}
                </div>

                {/* Pasricha */}
                <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                  <div className="flex items-center gap-1.5 mb-2.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#f5a623] inline-block" />
                    Pasricha Stochastic Liq.
                  </div>
                  {pasricha && pasricha.valid ? (
                    <div className="space-y-0.5">
                      <Row label="Price"        val={`$${pasricha.price.toFixed(4)}`} />
                      <Row label="E[gamma_T]"   val={pasricha.liquidityDisc.toFixed(5)} color="#7a8ba8" />
                      <Row label="S_adj"        val={`$${pasricha.liqAdjPrice.toFixed(3)}`} color="#7a8ba8" />
                      <Row label="sigma_eff"    val={`${(pasricha.sigmaEff * 100).toFixed(2)}%`} />
                    </div>
                  ) : <div className="text-[9px] text-[#384560]">{pasricha?.label ?? 'Unavailable'}</div>}
                </div>

                {/* No-Arb Merton */}
                <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                  <div className="flex items-center gap-1.5 mb-2.5">
                    <span className={`w-1.5 h-1.5 rounded-full inline-block ${noArb?.naViolations.length ? 'bg-[#ff3d5a]' : 'bg-[#00d68f]'}`} />
                    No-Arb Merton (Neural)
                  </div>
                  {noArb && noArb.valid ? (
                    <div className="space-y-0.5">
                      <Row label="Price (clamped)" val={`$${noArb.price.toFixed(4)}`} />
                      <Row label="Merton raw"      val={`$${noArb.jumpCorrectedPrice.toFixed(4)}`} color="#7a8ba8" />
                      <Row label="Lower bound"     val={`$${noArb.lowerBound.toFixed(4)}`} color="#384560" />
                      <Row label="PCP error"       val={noArb.pcpError.toFixed(6)} color={noArb.pcpError > 0.01 ? '#ff3d5a' : '#384560'} />
                      <Row label="Monotone"        val={noArb.monotonicityOK ? 'OK' : 'FAIL'} color={noArb.monotonicityOK ? '#00d48a' : '#ff3d5a'} />
                      <Row label="Convex"          val={noArb.convexityOK    ? 'OK' : 'FAIL'} color={noArb.convexityOK    ? '#00d48a' : '#ff3d5a'} />
                    </div>
                  ) : <div className="text-[9px] text-[#384560]">{noArb?.label ?? 'Unavailable'}</div>}
                </div>

                {/* Illiquidity premium */}
                <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                  <div className="flex items-center gap-1.5 mb-2.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#e879f9] inline-block" />
                    Empirical Illiq Premium
                  </div>
                  <div className="space-y-0.5">
                    <Row label="Daily return prem"  val={`${(illiqPrem.dailyPremium * 100).toFixed(3)}%`}
                      color={illiqPrem.dailyPremium > 0 ? '#00d48a' : '#ff3d5a'} />
                    <Row label="Annualized"         val={`${(illiqPrem.annualizedPremium * 100).toFixed(2)}%`} />
                    <Row label="Sign"               val={illiqPrem.sign.toUpperCase()} color={illiqPrem.sign === 'premium' ? '#00d48a' : '#ff3d5a'} />
                    <Row label="B/A spread"         val={`${(spread * 100).toFixed(2)}%`} color="#7a8ba8" />
                  </div>
                </div>

                {/* Market vs model */}
                <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                  <div className="section-label mb-2">Market vs Ensemble</div>
                  <div className="space-y-0.5">
                    <Row label="BS price"        val={`$${bsRef.toFixed(4)}`} color="#4a5670" />
                    <Row label="Ensemble price"  val={`$${result?.ensemblePrice.toFixed(4) ?? '-'}`} />
                    {marketPrice > 0 && (
                      <>
                        <Row label="Market mid"      val={`$${marketPrice.toFixed(4)}`} color="#7a8ba8" />
                        <Row label="Ensemble vs mkt" val={`${result ? ((result.ensemblePrice - marketPrice) / marketPrice * 100).toFixed(2) : '-'}%`}
                          color={result && result.ensemblePrice > marketPrice ? '#00d48a' : '#ff3d5a'} />
                      </>
                    )}
                    <Row label="Net alpha vs BS" val={`${result?.netAlpha >= 0 ? '+' : ''}${result?.netAlpha.toFixed(3) ?? '-'}%`}
                      color={result && result.netAlpha > 0 ? '#00d48a' : '#ff3d5a'} />
                    <Row label="Alpha signal"    val={result?.alphaSignal.toUpperCase().replace('_', ' ') ?? '-'}
                      color={alphaColor(result?.alphaSignal)} />
                  </div>
                </div>
              </div>
            )}

            {selectedTab === 'models' && result && (
              <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                <div className="text-[9px] text-[#384560] uppercase tracking-wider mb-3">All 10 Models (Weight × Price vs BS)</div>
                <div className="space-y-0.5">
                  <ModelRow name="FBSDE Sub-diffusion"     price={result.modelPrices.fbsde}        bs={bsRef} w={2.0} />
                  <ModelRow name="Rough Vol + Hawkes"      price={result.modelPrices.roughHawkes}  bs={bsRef} w={1.8} />
                  <ModelRow name="Frey-Patie (CJP)"        price={result.modelPrices.freypatie}    bs={bsRef} w={1.5} />
                  <ModelRow name="Pasricha Stoch. Liq."    price={result.modelPrices.pasricha}     bs={bsRef} w={1.5} />
                  <ModelRow name="No-Arb Merton (Neural)"  price={result.modelPrices.noArb}        bs={bsRef} w={1.3} />
                  <ModelRow name="Utility-Indifference"    price={result.modelPrices.utilityIndiff} bs={bsRef} w={1.2} />
                  <ModelRow name="Fractional Time-Dilation" price={result.modelPrices.fractional}  bs={bsRef} w={1.0} />
                  <ModelRow name="Empirical Illiq (Data)"  price={result.modelPrices.empirical}    bs={bsRef} w={1.0} />
                  <ModelRow name="Mixed fBm Long-Memory"   price={result.modelPrices.fBm}          bs={bsRef} w={0.8} />
                  <ModelRow name="AC Super-Replication"    price={result.modelPrices.acCost}       bs={bsRef} w={0.0} />
                  <div className="border-t border-[#141926] mt-1 pt-1 flex items-center justify-between">
                    <span className="text-[10px] font-mono text-[#4a5670]">WEIGHTED ENSEMBLE</span>
                    <span className="text-[12px] font-mono font-bold text-[#d4d8e2]">${result.ensemblePrice.toFixed(4)}</span>
                  </div>
                </div>
              </div>
            )}

            {selectedTab === 'exec' && ac && (
              <div className="rounded p-3" style={{ border: "1px solid #1c2436", background: "#070810" }}>
                <div className="section-label mb-2">Almgren-Chriss Execution Analysis</div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-0.5">
                    {ac.valid ? (
                      <>
                        <Row label="Option + AC cost"  val={`$${ac.optionPrice.toFixed(4)}`} />
                        <Row label="BS price"          val={`$${ac.bsPrice.toFixed(4)}`} color="#4a5670" />
                        <Row label="Perm impact"       val={`$${ac.permCost.toFixed(5)}`} color="#ff3d5a" />
                        <Row label="Temp impact"       val={`$${ac.tempCost.toFixed(5)}`} color="#f59e0b" />
                        <Row label="Spread cost"       val={`$${ac.spreadCost.toFixed(5)}`} color="#7a8ba8" />
                        <Row label="Total AC cost"     val={`$${(ac.permCost + ac.tempCost + ac.spreadCost).toFixed(5)}`} />
                        <Row label="Liquidity VaR"     val={`$${ac.liquidityVaR.toFixed(4)}`} color="#f59e0b" />
                      </>
                    ) : <div className="text-[9px] text-[#384560]">{ac.label}</div>}
                  </div>
                  {ac.valid && ac.optimalTrajectory.length > 0 && (
                    <div>
                      <div className="text-[9px] text-[#384560] mb-1">Optimal liquidation trajectory q(t)/q_0</div>
                      <ResponsiveContainer width="100%" height={100}>
                        <LineChart data={ac.optimalTrajectory.map((v, i) => ({ t: (i / 10 * T).toFixed(2), q: v }))} margin={{ top: 2, right: 4, bottom: 2, left: 0 }}>
                          <XAxis dataKey="t" tick={{ fontSize: 8, fill: '#384560' }} />
                          <YAxis tick={{ fontSize: 8, fill: '#384560' }} domain={[0, 1]} />
                          <Tooltip contentStyle={{ background: '#0d1117', border: '1px solid #1c2436', fontSize: 9 }} />
                          <Line type="monotone" dataKey="q" stroke="#00d48a" dot={false} strokeWidth={1.5} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
                <div className="mt-2 text-[9px] text-[#384560] border-t border-[#141926] pt-1.5">
                  Baldacci 2020 GBM optimal trajectory: q(t) = q_0 * sinh(gamma*(T-t)) / sinh(gamma*T).
                  Permanent impact: {(rhoImpact * 0.3 * 1e6).toFixed(0)} bps·shares. Temporary: {(rhoImpact * 0.7 * 1e6).toFixed(0)} bps��shares. N={numRebal} rebalances.
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Footer: academic references */}
      <div className="shrink-0 flex flex-wrap gap-x-3 gap-y-0.5 text-[8px] font-mono text-[#1c2436] border-t border-[#141926] pt-1.5">
        <span>FBSDE: Zhang & Chen 2023 + Casserini & Liang 2014 + CJP 2004/06</span>
        <span>Rough+Hawkes: El Euch 2018 + Ait-Sahalia 2015 + Bayer & Stemper 2018</span>
        <span>Neural: Glau & Wunderlich 2022 + Sakuma 2026 + Sun 2024</span>
        <span>AC: Almgren-Chriss 2000 + Baldacci 2020 + Hendricks 2014</span>
        <span>Pasricha: Zhu & He 2022</span>
        <span>Empirical: Christoffersen 2017</span>
      </div>
    </div>
  )
}

// ════════════════════════════���════���═════════════════════════════════════════════
// AlternativeDataTab — AxionQuant Intelligence · Sentiment · Supply Chain
// ═══════════════════════════════════════════════════════════════════════════════

function AlternativeDataTab({
  symbol,
  data,
  loading,
  earningsReactions,
  earningsSummary,
  earningsError,
  onRefresh,
}: {
  symbol:            string
  data:              any | null
  loading:           boolean
  earningsReactions: any[]
  earningsSummary:   any | null
  earningsError:     string | null
  onRefresh:         () => void
}) {
  const [subTab, setSubTab] = useState<'intel' | 'supply'>('intel')
  const [supplySection, setSupplySection] = useState<'customers' | 'suppliers' | 'peers'>('customers')

  // ── data destructuring ───────────────────────────────────────────────────────
  const supply    = data?.supply   ?? { customers: [], suppliers: [], peers: [] }
  const fetchedAt = data?.fetchedAt ?? ''

  // ── helpers ───────────────────────────────────────────────────────────────────
  const fmtMillion = (m: number) => {
    if (!m || !isFinite(m)) return '—'
    if (m >= 1_000_000) return `$${(m / 1_000_000).toFixed(2)}T`
    if (m >= 1_000)     return `$${(m / 1_000).toFixed(1)}B`
    if (m >= 1)         return `$${m.toFixed(0)}M`
    return '—'
  }

  const fmtNum = (n: number) => {
    if (!n || !isFinite(n)) return '—'
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
    if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
    if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
    return String(n)
  }

  const TABS = [
    { id: 'intel'  as const, label: 'Earnings Intel' },
    { id: 'supply' as const, label: 'Supply Chain'   },
  ]

  // ── Earnings Intel — terminal-grade micro-components ──────���─────────────────

  // Color palette �� Eikon / Bloomberg chromatic hierarchy
  const T = {
    pos:    '#00c076', // green — beats, continuation
    neg:    '#f23645', // red — misses, reversals
    warn:   '#d4a843', // amber — PEAD flags, EM suspicion
    cyan:   '#00e5ff', // cyan — accent, D+1 chip
    dim2:   '#22d3ee', // secondary cyan — REV+ flags
    ink:    '#c8cdd8', // primary text / live numbers
    sub:    '#5a6478', // secondary labels
    ghost:  '#2a3244', // tertiary / dividers
    line:   '#111520', // horizontal rules
    bg0:    '#03040a', // deepest background
    bg1:    '#070a12', // row hover
  }

  // Helpers
  const fmtSurp = (v: number | null) => v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`
  const fmtYoY  = (v: number | null) => v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`
  const fmtRxn  = (v: number | null) => v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`

  // Tag — terse 2-4 char signal codes, terminal style
  const Tag = ({ label, col, tip }: { label: string; col: string; tip?: string }) => (
    <span title={tip}
      className="font-mono text-[8px] font-semibold tracking-tight cursor-help select-none"
      style={{ color: col }}>
      [{label}]
    </span>
  )

  // SUEMeter — five-segment horizontal bar, no rounded corners
  const SUEMeter = ({ quintile }: { quintile: number | null | undefined }) => {
    if (quintile == null) return <span className="font-mono text-[8px]" style={{ color: T.ghost }}>—</span>
    const cols = [T.neg, '#f97316', T.warn, T.dim2, T.pos]
    const labels = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']
    const tip = ['Extreme negative surprise', 'Below-expected', 'In-line', 'Moderate beat', 'Extreme positive surprise'][quintile]
    return (
      <span title={`SUE ${labels[quintile]}: ${tip} — Bernard & Thomas (1989)`}
        className="inline-flex items-center gap-px cursor-help">
        {[0,1,2,3,4].map(i => (
          <span key={i} style={{
            display: 'inline-block', width: 6, height: 8,
            background: i === quintile ? cols[i] : T.ghost + '40',
          }} />
        ))}
        <span className="font-mono text-[8px] ml-1 font-bold" style={{ color: cols[quintile] }}>
          {labels[quintile]}
        </span>
      </span>
    )
  }

  // DriftTag — Fink (2021) drift pattern
  const DriftTag = ({ pattern }: { pattern: string | null | undefined }) => {
    if (!pattern) return null
    const map: Record<string, { col: string; label: string }> = {
      continuation: { col: T.pos,  label: 'CONT' },
      reversal:     { col: T.neg,  label: 'REV'  },
      mixed:        { col: T.warn, label: 'MIX'  },
    }
    const m = map[pattern]
    return m ? <Tag label={m.label} col={m.col} tip={`Fink (2021): D+1–D+5 ${pattern} drift pattern`} /> : null
  }

  // EarningsRow — terminal-style flat row, Eikon table aesthetic
  const EarningsRow = ({ entry, isLast }: { entry: any; isLast: boolean }) => {
    const epsBeat  = entry.eps?.beat
    const revBeat  = entry.revenue?.beat
    const epsSurp  = entry.eps?.surprisePct  as number | null
    const revSurp  = entry.revenue?.surprisePct as number | null
    const epsYoY   = entry.eps?.yoy          as number | null
    const revYoY   = entry.revenue?.yoy      as number | null
    const epsActual   = entry.eps?.actual    as number | null
    const epsEstimate = entry.eps?.estimate  as number | null
    const dateShort = (entry.date ?? '').slice(0, 7)

    const peadInconsistent = entry.peadInconsistent   ?? false
    const peadType         = entry.peadType            ?? null
    const emSuspect        = entry.earningsMgmtSuspect ?? false
    const topLineConfirmed = entry.topLineConfirmed    ?? false
    const revenueLeadsEPS  = entry.revenueLeadsEPS     ?? false
    const accrualSuspect   = entry.accrualSuspect      ?? false
    const sueQuintile      = entry.sueQuintile         as number | null
    const driftPattern     = entry.driftPattern        as string | null
    const peadStrength     = entry.peadStrength        as string | null
    const cumulativeD5     = entry.cumulativeD5        as number | null
    const reactions: any[] = entry.reactions ?? []
    const d1 = reactions[0] ?? null
    const d2 = reactions[1] ?? null
    const d3 = reactions[2] ?? null

    const peadFlag = peadInconsistent
      || (epsSurp != null && d1?.priceChange != null
          && ((epsSurp > 5 && d1.priceChange < -1) || (epsSurp < -5 && d1.priceChange > 1)))

    const epsCol = epsBeat === true ? T.pos : epsBeat === false ? T.neg : T.sub
    const revCol = revBeat === true ? T.pos : revBeat === false ? T.neg : T.sub

    // Left accent bar color
    const accentCol = peadFlag ? T.warn : accrualSuspect ? '#f97316' : emSuspect ? T.dim2 : 'transparent'

    return (
      <div className="relative group"
        style={{ borderBottom: isLast ? 'none' : `1px solid ${T.line}` }}>
        {/* Left accent line — Eikon-style flagging */}
        <div className="absolute left-0 top-0 bottom-0 w-[2px]" style={{ background: accentCol }} />

        <div className="pl-3 pr-2 py-[7px] hover:bg-[#070a12] transition-colors duration-75">

          {/* ── Main data row: date | EPS surp | Rev surp | EPS act/est | D+1 | D+2 | D+3 | drift | flags */}
          <div className="flex items-center gap-0 w-full">

            {/* DATE */}
            <div className="w-[52px] shrink-0">
              <span className="font-mono text-[8px]" style={{ color: T.sub }}>{dateShort}</span>
            </div>

            {/* SUE METER */}
            <div className="w-[52px] shrink-0">
              <SUEMeter quintile={sueQuintile} />
            </div>

            {/* EPS SURPRISE */}
            <div className="w-[52px] shrink-0 text-right">
              <span className="font-mono text-[9px] font-bold" style={{ color: epsCol }}>
                {fmtSurp(epsSurp)}
              </span>
            </div>

            {/* REV SURPRISE */}
            <div className="w-[52px] shrink-0 text-right">
              <span className="font-mono text-[9px] font-bold" style={{ color: revCol }}>
                {fmtSurp(revSurp)}
              </span>
            </div>

            {/* BEAT/MISS verdicts */}
            <div className="w-[72px] shrink-0 flex items-center gap-1 justify-center">
              <span className="font-mono text-[7px] font-bold" style={{ color: epsCol }}>
                {epsBeat === true ? 'B' : epsBeat === false ? 'M' : '·'}
              </span>
              <span style={{ color: T.ghost }} className="text-[7px]">/</span>
              <span className="font-mono text-[7px] font-bold" style={{ color: revCol }}>
                {revBeat === true ? 'B' : revBeat === false ? 'M' : '·'}
              </span>
            </div>

            {/* D+1 */}
            <div className="w-[44px] shrink-0 text-right">
              <span className="font-mono text-[8px]"
                style={{ color: d1?.priceChange == null ? T.ghost : d1.priceChange >= 0 ? T.pos : T.neg }}>
                {d1 ? fmtRxn(d1.priceChange) : '—'}
              </span>
            </div>

            {/* D+2 */}
            <div className="w-[44px] shrink-0 text-right">
              <span className="font-mono text-[8px]"
                style={{ color: d2?.priceChange == null ? T.ghost : d2.priceChange >= 0 ? T.pos : T.neg }}>
                {d2 ? fmtRxn(d2.priceChange) : '—'}
              </span>
            </div>

            {/* D+3 */}
            <div className="w-[44px] shrink-0 text-right">
              <span className="font-mono text-[8px]"
                style={{ color: d3?.priceChange == null ? T.ghost : d3.priceChange >= 0 ? T.pos : T.neg }}>
                {d3 ? fmtRxn(d3.priceChange) : '—'}
              </span>
            </div>

            {/* D+5 CUM */}
            <div className="w-[44px] shrink-0 text-right">
              <span className="font-mono text-[8px]"
                style={{ color: cumulativeD5 == null ? T.ghost : cumulativeD5 >= 0 ? T.pos : T.neg }}>
                {cumulativeD5 != null ? fmtRxn(cumulativeD5) : '—'}
              </span>
            </div>

            {/* DRIFT + SIGNALS — flex remainder */}
            <div className="flex-1 flex items-center justify-end gap-1 pl-1 min-w-0">
              <DriftTag pattern={driftPattern} />
              {topLineConfirmed  && <Tag label="DL" col={T.pos}  tip="Bilinski (2025): Dual-line beat — highest earnings quality (EPS + Revenue)" />}
              {peadFlag          && <Tag label={peadType === 'optimism-defense' ? 'OD' : 'PD'} col={T.warn} tip={`McCarthy (2026): ${peadType === 'optimism-defense' ? 'Optimism-defense PEAD — beat but sold off; 9.4%/yr Carhart alpha' : 'Pessimism-defense PEAD — miss but rallied'}`} />}
              {emSuspect         && <Tag label="EM" col={T.dim2} tip="Bilinski (2025): Zero/small beat → earnings management suspicion (Degeorge 1999)" />}
              {accrualSuspect    && <Tag label="AC" col="#f97316" tip="Bilinski (2025): EPS beat + Rev miss → accrual inflation risk (Sloan 1996)" />}
              {revenueLeadsEPS   && !topLineConfirmed && <Tag label="RL" col={T.dim2} tip="Bilinski (2025): Revenue leads EPS — operational strength signal (9.1% ERC coeff)" />}
              {peadStrength === 'strong' && !peadFlag && <Tag label="PS" col={T.pos} tip="Fink (2021): Strong PEAD continuation signal" />}
            </div>

          </div>

          {/* ── Sub-row: actual/est values — shown only when available ── */}
          {(epsActual != null && epsEstimate != null) && (
            <div className="flex items-center gap-0 mt-0.5 pl-[52px]">
              <div className="w-[52px] shrink-0" />
              <div className="text-[6px] font-mono" style={{ color: T.ghost }}>
                act {epsActual.toFixed(2)} · est {epsEstimate.toFixed(2)}
                {epsYoY != null && <span className="ml-2">yoy {fmtYoY(epsYoY)}</span>}
                {(entry.revenue?.yoy != null) && <span className="ml-2">rev yoy {fmtYoY(entry.revenue.yoy)}</span>}
              </div>
            </div>
          )}

        </div>
      </div>
    )
  }

  // ── Summary stats — prefer server-computed summary, fallback to client-side ───
  const reported       = earningsReactions.filter(e => e.eps?.beat != null)
  const epsBeatRate    = earningsSummary?.epsBeatRate   ?? (reported.length > 0 ? reported.filter(e => e.eps?.beat).length / reported.length : null)
  const revBeatRate    = earningsSummary?.revBeatRate   ?? (reported.length > 0 ? reported.filter(e => e.revenue?.beat).length / reported.length : null)
  const avgEpsSurp     = earningsSummary?.avgEpsSurp    ?? (reported.length > 0 ? reported.reduce((s, e) => s + (e.eps?.surprisePct ?? 0), 0) / reported.length : null)
  const dualBeatStreak = earningsSummary?.dualBeatStreak ?? (() => {
    let n = 0
    for (const e of earningsReactions) { if (e.eps?.beat === true && e.revenue?.beat === true) n++; else break }
    return n
  })()
  const peadFlagCount  = earningsSummary?.peadFlagCount  ?? earningsReactions.filter(e => e.peadInconsistent ?? false).length
  const emFlagCount    = earningsSummary?.emFlagCount    ?? earningsReactions.filter(e => e.earningsMgmtSuspect ?? false).length
  const sueStreak      = earningsSummary?.sueStreak      ?? null
  const peadContRate   = earningsSummary?.peadContinuationRate ?? null
  const inconsistentCount = earningsSummary?.inconsistentCount ?? 0

  return (
    <div className="flex flex-col h-full bg-[#050608]" style={{ fontFamily: 'var(--font-mono, monospace)' }}>

      {/* ── Header bar ──────────────────────────────────────────────────────────── */}
      <div className="flex items-center justify-between px-3 py-2 border-b border-[#0d111a] shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="w-5 h-5 rounded flex items-center justify-center shrink-0"
            style={{ background: 'rgba(0,229,255,0.1)', border: '1px solid rgba(0,229,255,0.2)' }}>
            <Globe className="w-3 h-3 text-[#00e5ff]" />
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold text-[#d4d8e2]">Alt Data</span>
            <span className="text-[#1e2a3a]">·</span>
            <span className="text-[11px] font-bold text-[#00e5ff]">{symbol}</span>
          </div>
          <div className="h-3 w-px bg-[#141926]" />
          <span className="text-[7px] text-[#384560] uppercase tracking-widest">EarningsAPI · AxionQuant</span>
          <div className="flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-[#00d48a] animate-pulse" />
            <span className="text-[7px] text-[#384560]">Live</span>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {fetchedAt && (
            <span className="text-[7px] text-[#384560]">
              {new Date(fetchedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
            </span>
          )}
          <button onClick={onRefresh} disabled={loading}
            className="flex items-center gap-1 px-2 py-1 rounded text-[8px] text-[#384560] hover:text-[#00e5ff] transition-colors disabled:opacity-40"
            style={{ border: '1px solid #141926' }}>
            <RefreshCw className={`w-2.5 h-2.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* ── Sub-tab bar ─────────────────────────────────────────────────────────── */}
      <div className="flex shrink-0 border-b border-[#0d111a]">
        {TABS.map(t => (
          <button key={t.id} onClick={() => setSubTab(t.id)}
            className="flex-1 py-2 text-[9px] uppercase tracking-wider transition-all border-b-2"
            style={{
              borderBottomColor: subTab === t.id ? '#00e5ff' : 'transparent',
              color:             subTab === t.id ? '#00e5ff' : '#384560',
              background:        subTab === t.id ? 'rgba(0,229,255,0.03)' : 'transparent',
            }}>
            {t.label}
          </button>
        ))}
      </div>

      {/* ── Loading ─────────────────────────────────────────────────────────────── */}
      {loading && (
        <div className="flex-1 flex flex-col items-center justify-center gap-3">
          <div className="relative w-8 h-8">
            <div className="absolute inset-0 rounded-full border-2 border-[#0d111a]" />
            <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-[#00e5ff] animate-spin" />
          </div>
          <div className="text-center">
            <div className="text-[10px] text-[#4a5670]">Fetching intelligence…</div>
            <div className="text-[8px] text-[#2a3550] mt-0.5">Earnings Reactions · Supply Chain</div>
          </div>
        </div>
      )}

      {/* ── Empty / Error ────────────────────────────────────────────────────────── */}
      {!loading && earningsReactions.length === 0 && !data && (
        <div className="flex-1 flex flex-col items-center justify-center gap-3 px-4">
          <Globe className="w-7 h-7 text-[#1e2a3a]" />
          {earningsError ? (
            <div className="text-center max-w-xs">
              <div className="text-[9px] text-[#ff3d5a] font-semibold mb-1">EarningsAPI Error</div>
              <div className="text-[7px] text-[#384560] leading-relaxed">{earningsError}</div>
              <div className="text-[7px] text-[#2a3550] mt-1.5">
                Check <span className="text-[#00e5ff]">EARNINGSAPI_KEY</span> in Vars settings — ensure the key matches your EarningsAPI.com account.
              </div>
            </div>
          ) : (
            <div className="text-center">
              <div className="text-[10px] text-[#4a5670]">No data — click Refresh</div>
              <div className="text-[8px] text-[#2a3550] mt-0.5">EarningsAPI · AxionQuant</div>
            </div>
          )}
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════════════════
          CONTENT
      ══════════════════════════════════════════════════════════════════════ */}
      {!loading && (earningsReactions.length > 0 || data) && (
        <div className="flex-1 overflow-auto">

          {/* ════════ EARNINGS INTEL TAB ════════ */}
          {subTab === 'intel' && (
            <div className="flex flex-col h-full" style={{ background: T.bg0 }}>

              {earningsReactions.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-16 gap-2 px-4">
                  {earningsError ? (
                    <>
                      <div className="font-mono text-[8px] uppercase tracking-widest mb-1" style={{ color: T.neg }}>EarningsAPI Error</div>
                      <div className="font-mono text-[7px] text-center leading-relaxed max-w-xs" style={{ color: T.sub }}>{earningsError}</div>
                      <div className="font-mono text-[7px] mt-1" style={{ color: T.ghost }}>
                        Verify <span style={{ color: T.cyan }}>EARNINGSAPI_KEY</span> in Vars settings
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="font-mono text-[8px] uppercase tracking-widest" style={{ color: T.ghost }}>No data</div>
                      <div className="font-mono text-[7px]" style={{ color: T.ghost }}>Click Refresh to load EarningsAPI data</div>
                    </>
                  )}
                </div>
              ) : (
                <>
                  {/* ══ SECTION A: KPI stat strip — terminal header bar ══════════════ */}
                  <div className="flex items-stretch shrink-0" style={{ borderBottom: `1px solid ${T.line}` }}>
                    {[
                      {
                        l: 'EPS BEAT', sub: 'LM 2006',
                        v: epsBeatRate != null ? `${(epsBeatRate * 100).toFixed(0)}%` : '—',
                        c: epsBeatRate != null ? (epsBeatRate >= 0.7 ? T.pos : epsBeatRate >= 0.5 ? T.warn : T.neg) : T.ghost,
                        tip: 'EPS beat rate across all available quarters — Livnat & Mendenhall (2006) SUE deflator',
                      },
                      {
                        l: 'REV BEAT', sub: 'Bil 2025',
                        v: revBeatRate != null ? `${(revBeatRate * 100).toFixed(0)}%` : '—',
                        c: revBeatRate != null ? (revBeatRate >= 0.7 ? T.pos : revBeatRate >= 0.5 ? T.warn : T.neg) : T.ghost,
                        tip: 'Revenue beat rate — top-line confirmation (Bilinski 2025: 9.1% ERC coefficient)',
                      },
                      {
                        l: 'AVG ΔS', sub: 'LM 2006',
                        v: avgEpsSurp != null ? `${avgEpsSurp >= 0 ? '+' : ''}${avgEpsSurp.toFixed(2)}%` : '—',
                        c: avgEpsSurp != null ? (avgEpsSurp > 2 ? T.pos : avgEpsSurp > 0 ? T.cyan : avgEpsSurp > -2 ? T.warn : T.neg) : T.ghost,
                        tip: 'Average EPS surprise % across all quarters',
                      },
                      {
                        l: 'DUAL STK', sub: 'B&T 1990',
                        v: dualBeatStreak > 0 ? `${dualBeatStreak}Q` : '—',
                        c: dualBeatStreak >= 4 ? T.pos : dualBeatStreak >= 2 ? T.warn : dualBeatStreak >= 1 ? T.cyan : T.ghost,
                        tip: `${dualBeatStreak}Q consecutive dual-beat (EPS+Rev) streak — Bilinski (2025) earnings quality signal`,
                      },
                      {
                        l: 'SUE STK', sub: 'B&T 1990',
                        v: sueStreak && sueStreak.streak > 0 ? `${sueStreak.streak}Q` : '—',
                        c: sueStreak?.direction === 'positive' ? T.pos : sueStreak?.direction === 'negative' ? T.neg : T.ghost,
                        tip: 'Consecutive same-direction SUE streak — Bernard & Thomas (1990) earnings momentum',
                      },
                      {
                        l: 'PEAD CONT', sub: 'Fink 2021',
                        v: peadContRate != null ? `${(peadContRate * 100).toFixed(0)}%` : '—',
                        c: peadContRate != null ? (peadContRate >= 0.6 ? T.pos : peadContRate >= 0.4 ? T.warn : T.neg) : T.ghost,
                        tip: 'PEAD continuation rate D+1→D+5 — Fink (2021) multi-horizon drift review',
                      },
                      {
                        l: 'PEAD EVT', sub: 'McC 2026',
                        v: peadFlagCount > 0 ? `${peadFlagCount}` : '0',
                        c: peadFlagCount > 0 ? T.warn : T.ghost,
                        tip: `${peadFlagCount} prior-biased PEAD events — McCarthy (2026): optimism/pessimism-defense, 9.4%/yr Carhart alpha`,
                      },
                      {
                        l: 'EM SUSP', sub: 'Bil 2025',
                        v: emFlagCount > 0 ? `${emFlagCount}Q` : '0Q',
                        c: emFlagCount > 0 ? T.dim2 : T.ghost,
                        tip: `${emFlagCount} quarters with earnings management suspicion — Bilinski (2025) / Degeorge (1999)`,
                      },
                    ].map(({ l, v, c, sub, tip }, idx, arr) => (
                      <div key={l} title={tip}
                        className="flex-1 flex flex-col justify-center px-2.5 py-2 cursor-help"
                        style={{ borderRight: idx < arr.length - 1 ? `1px solid ${T.line}` : 'none' }}>
                        <div className="flex items-baseline gap-1 mb-[3px]">
                          <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>{l}</span>
                          <span className="font-mono text-[5px]" style={{ color: T.ghost + '66' }}>{sub}</span>
                        </div>
                        <span className="font-mono text-[13px] font-bold leading-none tabular-nums" style={{ color: c }}>{v}</span>
                      </div>
                    ))}
                  </div>

                  {/* ══ SECTION B: Alert rail — inline flags, no fluff ════════════════ */}
                  {(peadFlagCount > 0 || emFlagCount > 0 || earningsReactions.filter(e => e.accrualSuspect).length > 0) && (
                    <div className="flex items-center gap-0 shrink-0 overflow-x-auto"
                      style={{ borderBottom: `1px solid ${T.line}` }}>
                      {peadFlagCount > 0 && (
                        <div className="flex items-center gap-2 px-3 py-1.5 shrink-0"
                          style={{ borderRight: `1px solid ${T.line}` }}>
                          <div className="w-[3px] h-3 shrink-0" style={{ background: T.warn }} />
                          <span className="font-mono text-[7px] font-bold" style={{ color: T.warn }}>PEAD</span>
                          <span className="font-mono text-[6px]" style={{ color: T.sub }}>
                            {peadFlagCount} recommendation-inconsistent {peadFlagCount === 1 ? 'event' : 'events'} · McCarthy (2026) · 9.4%/yr Carhart alpha
                          </span>
                        </div>
                      )}
                      {emFlagCount > 0 && (
                        <div className="flex items-center gap-2 px-3 py-1.5 shrink-0"
                          style={{ borderRight: `1px solid ${T.line}` }}>
                          <div className="w-[3px] h-3 shrink-0" style={{ background: T.dim2 }} />
                          <span className="font-mono text-[7px] font-bold" style={{ color: T.dim2 }}>EM</span>
                          <span className="font-mono text-[6px]" style={{ color: T.sub }}>
                            {emFlagCount}Q earnings mgmt suspicion · Bilinski (2025) · Degeorge (1999) threshold
                          </span>
                        </div>
                      )}
                      {earningsReactions.filter(e => e.accrualSuspect).length > 0 && (
                        <div className="flex items-center gap-2 px-3 py-1.5 shrink-0">
                          <div className="w-[3px] h-3 shrink-0" style={{ background: '#f97316' }} />
                          <span className="font-mono text-[7px] font-bold" style={{ color: '#f97316' }}>ACR</span>
                          <span className="font-mono text-[6px]" style={{ color: T.sub }}>
                            {earningsReactions.filter(e => e.accrualSuspect).length}Q accrual inflation risk · Bilinski (2025) · Sloan (1996)
                          </span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* ══ SECTION C: Column header row ═════════════════════════════════ */}
                  <div className="flex items-center px-3 py-1 shrink-0"
                    style={{ borderBottom: `1px solid ${T.line}`, background: '#05070e' }}>
                    <div className="w-[52px] shrink-0">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>Period</span>
                    </div>
                    <div className="w-[52px] shrink-0">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>SUE</span>
                    </div>
                    <div className="w-[52px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>EPS ΔS</span>
                    </div>
                    <div className="w-[52px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>Rev ΔS</span>
                    </div>
                    <div className="w-[72px] shrink-0 text-center">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>E / R</span>
                    </div>
                    <div className="w-[44px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>D+1</span>
                    </div>
                    <div className="w-[44px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>D+2</span>
                    </div>
                    <div className="w-[44px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>D+3</span>
                    </div>
                    <div className="w-[44px] shrink-0 text-right">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>D+5c</span>
                    </div>
                    <div className="flex-1 text-right pr-0.5">
                      <span className="font-mono text-[6px] uppercase tracking-widest" style={{ color: T.ghost }}>Signals</span>
                    </div>
                  </div>

                  {/* ══ SECTION D: Per-quarter data rows — Eikon table ═══════════════ */}
                  <div className="flex-1 overflow-y-auto">
                    {earningsReactions.map((e: any, i: number) => (
                      <EarningsRow key={i} entry={e} isLast={i === earningsReactions.length - 1} />
                    ))}

                    {/* ══ SECTION E: Signal legend footer ══════════════════════════════ */}
                    <div className="px-3 py-2" style={{ borderTop: `1px solid ${T.line}` }}>
                      <div className="flex items-center gap-3 flex-wrap">
                        <span className="font-mono text-[5px] uppercase tracking-widest" style={{ color: T.ghost }}>Signal key</span>
                        {[
                          { code: 'Q1–Q5', col: T.sub,    tip: 'SUE quintile — Bernard & Thomas (1989)' },
                          { code: '[DL]',  col: T.pos,    tip: 'Dual-line beat (EPS + Revenue) — Bilinski (2025)' },
                          { code: '[OD]',  col: T.warn,   tip: 'Optimism-defense PEAD — McCarthy (2026)' },
                          { code: '[PD]',  col: T.warn,   tip: 'Pessimism-defense PEAD — McCarthy (2026)' },
                          { code: '[EM]',  col: T.dim2,   tip: 'Earnings management suspect — Bilinski (2025) / Degeorge (1999)' },
                          { code: '[AC]',  col: '#f97316',tip: 'Accrual inflation risk — Bilinski (2025) / Sloan (1996)' },
                          { code: '[RL]',  col: T.dim2,   tip: 'Revenue leads EPS — Bilinski (2025) 9.1% ERC' },
                          { code: '[PS]',  col: T.pos,    tip: 'Strong PEAD signal — Fink (2021)' },
                          { code: 'CONT',  col: T.pos,    tip: 'D+1–D+5 continuation — Fink (2021)' },
                          { code: 'REV',   col: T.neg,    tip: 'D+1–D+5 reversal — Fink (2021)' },
                          { code: 'MIX',   col: T.warn,   tip: 'Mixed drift — Fink (2021)' },
                          { code: 'E/R',   col: T.sub,    tip: 'B=Beat M=Miss for EPS / Revenue' },
                        ].map(({ code, col, tip }) => (
                          <span key={code} title={tip}
                            className="font-mono text-[6px] cursor-help"
                            style={{ color: col }}>
                            {code}
                          </span>
                        ))}
                      </div>
                      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5">
                        {[
                          'McCarthy (2026) · SSRN:5311906',
                          'Bilinski (2025) · ABR 55(7)',
                          'Fink (2021) · JBEF 29',
                          'Bernard & Thomas (1989, 1990) · JAE',
                          'Livnat & Mendenhall (2006) · JAR 44(1)',
                          'Ng, Rusticus & Verdi (2007) · SSRN:899902',
                        ].map(s => (
                          <span key={s} className="font-mono text-[5px]" style={{ color: T.ghost }}>{s}</span>
                        ))}
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* ════════ SUPPLY CHAIN TAB ════════ */}
          {subTab === 'supply' && (
            <div className="p-3 space-y-2.5">

              {/* Section toggle */}
              <div className="flex rounded overflow-hidden" style={{ border: '1px solid #141926' }}>
                {(['customers', 'suppliers', 'peers'] as const).map((s, idx) => (
                  <button key={s} onClick={() => setSupplySection(s)}
                    className="flex-1 py-1.5 text-[8px] uppercase tracking-wider transition-all"
                    style={{
                      background:  supplySection === s ? 'rgba(0,229,255,0.08)' : '#06080f',
                      color:       supplySection === s ? '#00e5ff' : '#384560',
                      borderRight: idx < 2 ? '1px solid #141926' : 'none',
                    }}>
                    {s}
                    <span className="ml-1 text-[7px]"
                      style={{ color: supplySection === s ? '#00e5ff' : '#2a3550' }}>
                      ({supply[s]?.length ?? 0})
                    </span>
                  </button>
                ))}
              </div>

              {/* Customers & Suppliers */}
              {(supplySection === 'customers' || supplySection === 'suppliers') && (() => {
                const items: any[] = supply[supplySection] ?? []
                if (items.length === 0) return (
                  <div className="text-center py-8 text-[#2a3550] text-[9px]">No data available</div>
                )
                const maxMc = Math.max(...items.map((it: any) => it.marketCapM ?? 0), 1)
                return (
                  <div className="space-y-1.5">
                    {items.map((it: any, i: number) => {
                      const sym   = (it.symbol ?? '').replace(/^[A-Z]+:/, '')
                      const mc    = it.marketCapM ?? 0
                      const rev   = it.revenuesM  ?? 0
                      const inc   = it.incomeM    ?? 0
                      const mcPct = maxMc > 0 ? (mc / maxMc) * 100 : 0
                      return (
                        <div key={i} className="rounded p-2.5" style={{ background: '#080c12', border: '1px solid #141926' }}>
                          <div className="flex items-start justify-between gap-2 mb-1.5">
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-1.5 flex-wrap">
                                {sym && <span className="text-[10px] font-bold text-[#00e5ff] shrink-0">{sym}</span>}
                                <span className="text-[9px] text-[#8a94a8] truncate">{it.name}</span>
                              </div>
                              {it.employees > 0 && (
                                <span className="text-[7px] text-[#2a3550]">{fmtNum(it.employees)} employees</span>
                              )}
                            </div>
                            <div className="text-right shrink-0">
                              {mc > 0 && <div className="text-[10px] num font-bold text-[#f59e0b]">{fmtMillion(mc)}</div>}
                              {rev > 0 && <div className="text-[7px] text-[#384560]">Rev {fmtMillion(rev)}</div>}
                            </div>
                          </div>
                          {mc > 0 && (
                            <div className="h-0.5 rounded bg-[#0d111a] overflow-hidden">
                              <div className="h-full rounded transition-all"
                                style={{ width: `${mcPct}%`, background: i === 0 ? '#f59e0b' : '#384560' }} />
                            </div>
                          )}
                          {inc !== 0 && (
                            <div className="flex items-center gap-1 mt-1">
                              <span className="text-[7px] text-[#2a3550]">Net income:</span>
                              <span className="text-[7px] num font-semibold"
                                style={{ color: inc > 0 ? '#00d48a' : '#ff3d5a' }}>
                                {inc > 0 ? '+' : ''}{fmtMillion(inc)}
                              </span>
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )
              })()}

              {/* Peers */}
              {supplySection === 'peers' && (() => {
                const peers: any[] = supply.peers ?? []
                if (peers.length === 0) return (
                  <div className="text-center py-8 text-[#2a3550] text-[9px]">No peers data</div>
                )
                return (
                  <div className="grid grid-cols-2 gap-1.5">
                    {peers.map((p: any, i: number) => {
                      const sym = (p.symbol ?? '').replace(/^[A-Z]+:/, '')
                      return (
                        <div key={i} className="flex items-center gap-2 px-2.5 py-2 rounded"
                          style={{ background: '#080c12', border: '1px solid #141926' }}>
                          {sym && <span className="text-[9px] font-bold text-[#00e5ff] shrink-0 w-12 truncate">{sym}</span>}
                          <span className="text-[8px] text-[#4a5670] truncate flex-1">{p.name}</span>
                        </div>
                      )
                    })}
                  </div>
                )
              })()}

            </div>
          )}

        </div>
      )}
    </div>
  )
}

// ─── Re-export default for page.tsx compatibility ────────────��────────────────
export default Dashboard

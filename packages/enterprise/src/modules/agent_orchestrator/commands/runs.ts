import { randomUUID } from 'node:crypto'
import { registerCommand } from '@open-mercato/shared/lib/commands'
import type { CommandHandler } from '@open-mercato/shared/lib/commands'
import type { EntityManager, FilterQuery } from '@mikro-orm/postgresql'
import { z } from 'zod'
import {
  AGENT_RUN_RUNNING_STATUS,
  AGENT_RUN_WAITING_EXTERNAL_STATUS,
  AgentRun,
  type AgentRunStatus,
} from '../data/entities'
import { agentTypeSchema } from '../data/validators'
import { emitAgentOrchestratorEvent } from '../events'
import { getRerunOfRunId } from '../lib/runtime/rerunContext'
import { invalidateAgentRunCache } from '../lib/crudCache'
import { costMicrosToColumns, createCostCurrencyResolver } from '../lib/pricing/costMoney'
import { externalRunStateSchema } from '../lib/runtime/externalRunState'

const createAgentRunSchema = z.object({
  tenantId: z.string().uuid(),
  organizationId: z.string().uuid(),
  agentId: z.string().min(1),
  input: z.unknown(),
  /** Parent run id for a nested sub-agent run (Phase 4); null/absent for top-level runs. */
  parentRunId: z.string().uuid().nullable().optional(),
  /**
   * Runtime that produced this run; half of the trace-ingestion idempotency key
   * `(runtime, externalRunId)`. Stamped at creation so a later trace POST for the
   * same run upserts THIS row instead of creating a duplicate. Optional + nullable
   * so existing callers keep compiling.
   */
  runtime: z.string().min(1).nullable().optional(),
  /** Runtime-native run id; the other half of the ingestion idempotency key. */
  externalRunId: z.string().min(1).nullable().optional(),
  /**
   * Native runtime (spec decision H2): when true and no `externalRunId` is
   * supplied, the command pre-generates the run's uuid and stamps
   * `externalRunId = id` in the SAME insert, so a later trace ingest for
   * `(runtime, externalRunId=runId)` upserts THIS row instead of creating a
   * shadow duplicate. Additive; ignored when an explicit `externalRunId` is set.
   */
  stampExternalRunIdFromId: z.boolean().optional(),
  /** `eval` marks a replay so it never skews the agent's production metrics. */
  source: z.enum(['runtime', 'eval']).optional(),
  /** Declared model id; stamped so the cockpit can show/filter runs by model. Null when the agent uses the tenant default. */
  model: z.string().min(1).max(100).nullable().optional(),
  /** Workflow process instance id this run belongs to (INVOKE_AGENT step); links the run to the process in traces. */
  workflowInstanceId: z.string().uuid().nullable().optional(),
  /** Workflow step id this run belongs to. */
  stepId: z.string().min(1).nullable().optional(),
  /** The step's attempt id — with instance + step it IS the invocation's identity. */
  invocationId: z.string().min(1).max(100).nullable().optional(),
  /**
   * The agent's DECLARED type, stamped onto the run record. Nullable + optional: an
   * agent that declares none, and every caller written before the declaration existed,
   * leave the column null.
   */
  agentType: agentTypeSchema.nullable().optional(),
  /** Display version stamped on the run: an explicit published version or `sha256:<first 16 hex>` of the definition hash. */
  agentVersion: z.string().min(1).max(50).nullable().optional(),
  /**
   * Registered runner key of a `runtime: 'external'` agent, stamped at creation
   * so a run that never reaches `waiting_external` is still visible to the
   * external-run sweeper (and settles only through the claim-token path).
   */
  externalRunner: z.string().min(1).max(100).nullable().optional(),
  /** Provisional deadline of an external run; `runs.wait_external` replaces it with the runner's. */
  externalExpiresAt: z.coerce.date().nullable().optional(),
})
export type CreateAgentRunInput = z.infer<typeof createAgentRunSchema>

/**
 * Data-honesty additive stamps (spec §3.2): confidence + token/cost fields are
 * optional — an ABSENT field leaves the column untouched, so existing callers
 * are byte-for-byte unaffected. Cost is an estimate computed by the caller
 * (see `lib/runtime/modelPricing.ts`), stored once, never recomputed at read.
 */
const runUsageStampSchema = z.object({
  inputTokens: z.number().int().nonnegative().nullable().optional(),
  outputTokens: z.number().int().nonnegative().nullable().optional(),
  costMinor: z.number().int().nonnegative().nullable().optional(),
  currency: z.string().length(3).nullable().optional(),
  costMicros: z.number().int().nonnegative().nullable().optional(),
  pricingVersionId: z.string().max(300).nullable().optional(),
  usageDetail: z.record(z.string(), z.unknown()).nullable().optional(),
  costBreakdown: z.record(z.string(), z.unknown()).nullable().optional(),
})

/**
 * Settlement claim of an external run: the `external_claimed_at` value
 * `runs.claim_external` returned (ISO). Absent/null for an unclaimed external
 * run settled by the process that started it. Ignored for native runs.
 */
const externalClaimTokenSchema = z.string().datetime().nullable().optional()

const completeAgentRunSchema = z
  .object({
    runId: z.string().uuid(),
    status: z.enum(['ok', 'error']),
    output: z.unknown().optional(),
    resultKind: z.enum(['research', 'proposal', 'artifact']).nullable().optional(),
    confidence: z.number().min(0).max(1).nullable().optional(),
    externalClaimToken: externalClaimTokenSchema,
  })
  .merge(runUsageStampSchema)
export type CompleteAgentRunInput = z.infer<typeof completeAgentRunSchema>

const failAgentRunSchema = z
  .object({
    runId: z.string().uuid(),
    errorMessage: z.string(),
    externalClaimToken: externalClaimTokenSchema,
  })
  .merge(runUsageStampSchema)
export type FailAgentRunInput = z.infer<typeof failAgentRunSchema>

/**
 * Apply the optional usage/cost stamps; absent (undefined) fields leave columns
 * untouched. The engine's micros cost becomes the run's `MoneyColumns` here, at
 * the command boundary, in the tenant's resolved currency.
 */
async function applyUsageStamp(
  run: AgentRun,
  input: z.infer<typeof runUsageStampSchema>,
  container: { resolve<T = unknown>(name: string): T },
): Promise<void> {
  if (input.inputTokens !== undefined) run.inputTokens = input.inputTokens
  if (input.outputTokens !== undefined) run.outputTokens = input.outputTokens
  if (input.costMinor !== undefined) run.costMinor = input.costMinor
  if (input.currency !== undefined) run.currency = input.currency
  if (input.costMicros !== undefined) {
    run.cost = await costMicrosToColumns(
      createCostCurrencyResolver(container),
      { tenantId: run.tenantId, organizationId: run.organizationId },
      input.costMicros,
      input.currency,
    )
  }
  if (input.pricingVersionId !== undefined) run.pricingVersionId = input.pricingVersionId
  if (input.usageDetail !== undefined) run.usageDetail = input.usageDetail
  if (input.costBreakdown !== undefined) run.costBreakdown = input.costBreakdown
}

export const createAgentRunCommand: CommandHandler<CreateAgentRunInput, { runId: string }> = {
  id: 'agent_orchestrator.runs.create',
  async execute(rawInput, ctx) {
    const input = createAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const selfStampedId =
      input.stampExternalRunIdFromId && !input.externalRunId ? randomUUID() : null
    const run = em.create(AgentRun, {
      source: input.source ?? 'runtime',
      ...(selfStampedId ? { id: selfStampedId } : {}),
      tenantId: input.tenantId,
      organizationId: input.organizationId,
      agentId: input.agentId,
      status: 'running' as AgentRunStatus,
      input: input.input,
      parentRunId: input.parentRunId ?? null,
      // Re-run lineage: only the top-level run of a trace-inspector re-run is
      // stamped; nested delegations carry parentRunId and skip it.
      rerunOfRunId: input.parentRunId ? null : getRerunOfRunId() ?? null,
      runtime: input.runtime ?? null,
      externalRunId: selfStampedId ?? input.externalRunId ?? null,
      model: input.model ?? null,
      workflowInstanceId: input.workflowInstanceId ?? null,
      stepId: input.stepId ?? null,
      invocationId: input.invocationId ?? null,
      agentType: input.agentType ?? null,
      agentVersion: input.agentVersion ?? null,
      externalRunner: input.externalRunner ?? null,
      externalExpiresAt: input.externalExpiresAt ?? null,
    })
    em.persist(run)
    await em.flush()
    await invalidateAgentRunCache(
      ctx.container,
      { id: run.id, tenantId: run.tenantId, organizationId: run.organizationId },
      'agent_orchestrator.runs.create',
    )

    await emitAgentOrchestratorEvent('agent_orchestrator.run.created', {
      id: run.id,
      agentId: run.agentId,
      tenantId: run.tenantId,
      organizationId: run.organizationId,
    }, { persistent: true })

    return { runId: run.id }
  },
}

export type SettleAgentRunResult = { runId: string; applied: boolean }

/**
 * Loads the run and applies `mutate` + flush. A native run is written as
 * before. An external run (`external_runner` set) is written only by the holder
 * of its settlement claim: inside one transaction a conditional UPDATE matching
 * `status = 'running' AND external_claimed_at = <token>` (`IS NULL` for an
 * unclaimed run settled by its starter) locks the row, and the settling flush
 * follows only when it matched. A stalled settler whose claim the sweeper took
 * over gets `applied: false` and must stop: no proposal, disposition or
 * workflow delivery. A settled external run that belongs to a workflow
 * invocation is marked `external_delivery_pending` in the same write.
 */
async function writeRunGuarded(
  em: EntityManager,
  runId: string,
  claimToken: string | null | undefined,
  mutate: (run: AgentRun) => Promise<void> | void,
  options: { settles: boolean },
): Promise<{ run: AgentRun; applied: boolean }> {
  const run = await em.findOne(AgentRun, { id: runId })
  if (!run) throw new Error(`[internal] agent run not found: ${runId}`)
  if (run.externalRunner == null) {
    await mutate(run)
    await em.flush()
    return { run, applied: true }
  }
  return em.transactional(async (tx) => {
    const affected = await tx.nativeUpdate(
      AgentRun,
      {
        id: runId,
        status: AGENT_RUN_RUNNING_STATUS,
        externalClaimedAt: claimToken ? new Date(claimToken) : null,
      },
      { updatedAt: new Date() },
    )
    if (affected === 0) return { run, applied: false }
    const locked = (await tx.findOne(AgentRun, { id: runId })) ?? run
    await mutate(locked)
    if (options.settles) locked.externalDeliveryPending = Boolean(locked.workflowInstanceId && locked.invocationId)
    await tx.flush()
    return { run: locked, applied: true }
  })
}

export const completeAgentRunCommand: CommandHandler<CompleteAgentRunInput, SettleAgentRunResult> = {
  id: 'agent_orchestrator.runs.complete',
  async execute(rawInput, ctx) {
    const input = completeAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const { run, applied } = await writeRunGuarded(
      em,
      input.runId,
      input.externalClaimToken,
      async (target) => {
        target.status = input.status
        target.output = input.output ?? null
        target.resultKind = input.resultKind ?? null
        if (input.confidence !== undefined) target.confidence = input.confidence
        await applyUsageStamp(target, input, ctx.container)
        // Forensic fact: stamped once at the terminal transition, never overwritten
        // (same flush as the status change — atomic per row).
        if (!target.completedAt) target.completedAt = new Date()
        target.updatedAt = new Date()
      },
      { settles: true },
    )
    if (!applied) return { runId: run.id, applied: false }
    await invalidateAgentRunCache(
      ctx.container,
      { id: run.id, tenantId: run.tenantId, organizationId: run.organizationId },
      'agent_orchestrator.runs.complete',
    )

    await emitAgentOrchestratorEvent('agent_orchestrator.run.completed', {
      id: run.id,
      agentId: run.agentId,
      status: run.status,
      resultKind: run.resultKind,
      tenantId: run.tenantId,
      organizationId: run.organizationId,
    }, { persistent: true })

    return { runId: run.id, applied: true }
  },
}

export const failAgentRunCommand: CommandHandler<FailAgentRunInput, SettleAgentRunResult> = {
  id: 'agent_orchestrator.runs.fail',
  async execute(rawInput, ctx) {
    const input = failAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const { run, applied } = await writeRunGuarded(
      em,
      input.runId,
      input.externalClaimToken,
      async (target) => {
        target.status = 'error'
        target.errorMessage = input.errorMessage
        // Failed runs still consumed tokens — stamp usage/cost when supplied.
        await applyUsageStamp(target, input, ctx.container)
        if (!target.completedAt) target.completedAt = new Date()
        target.updatedAt = new Date()
      },
      { settles: true },
    )
    if (!applied) return { runId: run.id, applied: false }
    await invalidateAgentRunCache(
      ctx.container,
      { id: run.id, tenantId: run.tenantId, organizationId: run.organizationId },
      'agent_orchestrator.runs.fail',
    )

    await emitAgentOrchestratorEvent('agent_orchestrator.run.completed', {
      id: run.id,
      agentId: run.agentId,
      status: run.status,
      errorMessage: run.errorMessage,
      tenantId: run.tenantId,
      organizationId: run.organizationId,
    }, { persistent: true })

    return { runId: run.id, applied: true }
  },
}

const runScopeSchema = z.object({
  runId: z.string().uuid(),
  tenantId: z.string().uuid(),
  organizationId: z.string().uuid(),
})

const waitExternalAgentRunSchema = runScopeSchema.extend({
  externalRunId: z.string().min(1).max(200),
  externalRunner: z.string().min(1).max(100),
  expiresAt: z.coerce.date(),
  state: externalRunStateSchema,
})
export type WaitExternalAgentRunInput = z.infer<typeof waitExternalAgentRunSchema>

/**
 * `running → waiting_external`: the external runner accepted the run. Stamps the
 * runtime-native id (trace-ingest key half), the runner key and the deadline
 * columns, and parks the settlement state in the run's `output`. Conditional on
 * `running`, so a run cancelled meanwhile stays put.
 */
export const waitExternalAgentRunCommand: CommandHandler<WaitExternalAgentRunInput, { runId: string; waiting: boolean }> = {
  id: 'agent_orchestrator.runs.wait_external',
  async execute(rawInput, ctx) {
    const input = waitExternalAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const head = await em.findOne(AgentRun, { id: input.runId, tenantId: input.tenantId, organizationId: input.organizationId })
    if (!head) throw new Error(`[internal] agent run not found: ${input.runId}`)
    if (head.status !== AGENT_RUN_RUNNING_STATUS || head.externalClaimedAt) return { runId: head.id, waiting: false }
    if (!head.externalRunner) head.externalRunner = input.externalRunner
    const { run, applied } = await writeRunGuarded(
      em,
      input.runId,
      null,
      (target) => {
        target.status = AGENT_RUN_WAITING_EXTERNAL_STATUS
        target.externalRunId = input.externalRunId
        target.externalRunner = input.externalRunner
        target.externalExpiresAt = input.expiresAt
        target.externalClaimedAt = null
        target.output = input.state
        target.updatedAt = new Date()
      },
      { settles: false },
    )
    if (!applied) return { runId: run.id, waiting: false }
    await invalidateAgentRunCache(
      ctx.container,
      { id: run.id, tenantId: run.tenantId, organizationId: run.organizationId },
      'agent_orchestrator.runs.wait_external',
    )
    return { runId: run.id, waiting: true }
  },
}

const claimExternalAgentRunSchema = runScopeSchema.extend({
  /**
   * Recovery mode: re-claim a run whose settlement was interrupted — still
   * `running` with a claim older than this instant. Absent: the normal
   * `waiting_external → running` claim.
   */
  interruptedClaimBefore: z.coerce.date().optional(),
  /**
   * Start recovery mode: claim an external run still `running` and never claimed
   * (it never reached `waiting_external`) that was created before this instant.
   */
  unclaimedCreatedBefore: z.coerce.date().optional(),
})
export type ClaimExternalAgentRunInput = z.infer<typeof claimExternalAgentRunSchema>

/**
 * Atomic claim of a waiting run for settlement: `waiting_external → running` in
 * one conditional UPDATE that stamps `external_claimed_at`. Exactly one of
 * concurrent `complete()` / `fail()` / sweeper / cancel calls wins; the others
 * see `claimed: false` and return the stored result. The winner then settles
 * through `runs.complete` / `runs.fail` / `runs.cancel`.
 *
 * With `interruptedClaimBefore` it instead re-claims an external run left
 * `running` by a settling process that died (claim older than the cutoff),
 * re-stamping the claim so concurrent sweepers recover it exactly once. With
 * `unclaimedCreatedBefore` it claims an external run stuck `running` before it
 * ever reached `waiting_external`. The returned `claimToken` is the stamped
 * claim; settlement presents it, so a superseded settler's write never lands.
 */
export type ClaimExternalAgentRunResult = {
  runId: string
  claimed: boolean
  /** The stamped `external_claimed_at` (ISO) — the token `runs.complete` / `runs.fail` must present. Null when not claimed. */
  claimToken: string | null
}

export const claimExternalAgentRunCommand: CommandHandler<ClaimExternalAgentRunInput, ClaimExternalAgentRunResult> = {
  id: 'agent_orchestrator.runs.claim_external',
  async execute(rawInput, ctx) {
    const input = claimExternalAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const scope = { id: input.runId, tenantId: input.tenantId, organizationId: input.organizationId }
    const now = new Date()
    const where: FilterQuery<AgentRun> = input.interruptedClaimBefore
      ? {
          ...scope,
          status: AGENT_RUN_RUNNING_STATUS,
          externalRunner: { $ne: null },
          externalClaimedAt: { $lt: input.interruptedClaimBefore },
        }
      : input.unclaimedCreatedBefore
        ? {
            ...scope,
            status: AGENT_RUN_RUNNING_STATUS,
            externalRunner: { $ne: null },
            externalClaimedAt: null,
            createdAt: { $lt: input.unclaimedCreatedBefore },
          }
        : { ...scope, status: AGENT_RUN_WAITING_EXTERNAL_STATUS }
    const affected = await em.nativeUpdate(AgentRun, where, {
      status: AGENT_RUN_RUNNING_STATUS,
      externalClaimedAt: now,
      updatedAt: now,
    })
    const claimed = affected > 0
    return { runId: input.runId, claimed, claimToken: claimed ? now.toISOString() : null }
  },
}

const cancelAgentRunSchema = runScopeSchema.extend({
  reason: z.string().min(1).max(200),
})
export type CancelAgentRunInput = z.infer<typeof cancelAgentRunSchema>

/** Terminal `cancelled` transition for a run the caller already claimed (status `running`). */
export const cancelAgentRunCommand: CommandHandler<CancelAgentRunInput, { runId: string; cancelled: boolean }> = {
  id: 'agent_orchestrator.runs.cancel',
  async execute(rawInput, ctx) {
    const input = cancelAgentRunSchema.parse(rawInput)
    const em = (ctx.container.resolve('em') as EntityManager).fork()
    const run = await em.findOne(AgentRun, { id: input.runId, tenantId: input.tenantId, organizationId: input.organizationId })
    if (!run) throw new Error(`[internal] agent run not found: ${input.runId}`)
    if (run.status !== 'running' && run.status !== 'waiting_external') return { runId: run.id, cancelled: false }
    run.status = 'cancelled'
    run.errorMessage = input.reason
    if (!run.completedAt) run.completedAt = new Date()
    run.updatedAt = new Date()
    await em.flush()
    await invalidateAgentRunCache(
      ctx.container,
      { id: run.id, tenantId: run.tenantId, organizationId: run.organizationId },
      'agent_orchestrator.runs.cancel',
    )
    await emitAgentOrchestratorEvent('agent_orchestrator.run.completed', {
      id: run.id,
      agentId: run.agentId,
      status: run.status,
      errorMessage: run.errorMessage,
      tenantId: run.tenantId,
      organizationId: run.organizationId,
    }, { persistent: true })
    return { runId: run.id, cancelled: true }
  },
}

registerCommand(createAgentRunCommand)
registerCommand(completeAgentRunCommand)
registerCommand(failAgentRunCommand)
registerCommand(waitExternalAgentRunCommand)
registerCommand(claimExternalAgentRunCommand)
registerCommand(cancelAgentRunCommand)

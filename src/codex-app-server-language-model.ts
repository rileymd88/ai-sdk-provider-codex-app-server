/**
 * CodexAppServerLanguageModel - implements AI SDK LanguageModelV3 interface
 */

import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3StreamPart,
  LanguageModelV3Content,
  LanguageModelV3ToolCall,
  LanguageModelV3ToolResult,
  LanguageModelV3ToolApprovalRequest,
  SharedV3Warning,
} from '@ai-sdk/provider';
import { parseProviderOptions } from '@ai-sdk/provider-utils';
import { randomUUID } from 'node:crypto';
import { AppServerClient } from './app-server-client.js';
import { SessionImpl } from './session.js';
import type {
  ApprovalMode,
  CodexAppServerProviderOptions,
  CodexAppServerSettings,
  CodexModelId,
  ReasoningEffort,
  SandboxMode,
  ThreadMode,
} from './types/index.js';
import { providerOptionsSchema } from './types/index.js';
import type {
  ProtocolApprovalPolicy,
  DynamicToolCallParams,
  DynamicToolCallResponse,
  DynamicToolSpec,
  RequestId,
  ProtocolSandboxMode,
  ProtocolSandboxPolicy,
  TurnStartParams,
} from './protocol/index.js';
import {
  buildConfigOverrides,
  mergeSettings,
  convertPrompt,
  extractPromptToolResults,
  cleanupTempFiles,
  resolveSdkMcpServers,
  safeJsonStringify,
  stopSdkMcpServers,
} from './converters/index.js';
import {
  StreamEmitter,
  NotificationRouter,
  createUsage,
} from './stream/index.js';
import type { SdkMcpServer } from './tools/sdk-mcp-server.js';

const DEFAULT_THREAD_MODE: ThreadMode = 'persistent';

interface PendingDynamicToolCall {
  requestId: RequestId;
  callId: string;
  toolName: string;
  input: string;
}

interface PendingDynamicTurn {
  threadId: string;
  turnId: string;
  session: SessionImpl;
  threadMode: ThreadMode;
  toolNames: string[];
  pendingCalls: Map<string, PendingDynamicToolCall>;
}

interface DynamicToolBridgeConfig {
  dynamicTools?: DynamicToolSpec[];
  toolChoiceInstruction?: string;
  handoffToolNames?: string[];
}

const MAX_TOOL_COERCION_DEPTH = 8;

const toRecord = (value: unknown): Record<string, unknown> | null => (
  value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
);

const parseJsonString = (value: string): unknown => {
  try {
    return JSON.parse(value);
  } catch {
    return undefined;
  }
};

const pickSchemaVariant = (schema: unknown): unknown => {
  const record = toRecord(schema);
  if (!record) {
    return schema;
  }
  const variants = Array.isArray(record.anyOf)
    ? record.anyOf
    : Array.isArray(record.oneOf)
      ? record.oneOf
      : null;
  if (!variants || variants.length === 0) {
    return schema;
  }
  const nonNull = variants.find((entry) => {
    const variant = toRecord(entry);
    return variant?.type !== 'null';
  });
  return nonNull ?? schema;
};

const extractSchemaType = (schema: unknown): string | null => {
  const record = toRecord(schema);
  if (!record) {
    return null;
  }
  if (typeof record.type === 'string') {
    return record.type;
  }
  if (Array.isArray(record.type)) {
    const nonNull = record.type.find((entry) => typeof entry === 'string' && entry !== 'null');
    return typeof nonNull === 'string' ? nonNull : null;
  }
  return null;
};

const splitStructuredLines = (value: string): string[] => {
  const compact = value.trim();
  if (!compact) {
    return [];
  }
  const lines = compact
    .split(/\r?\n+/)
    .map((entry) => entry.trim())
    .filter(Boolean);
  if (lines.length > 1) {
    return lines;
  }
  const csv = compact
    .split(',')
    .map((entry) => entry.trim())
    .filter(Boolean);
  return csv.length > 1 ? csv : lines;
};

const parseNameAndRationale = (line: string): { name: string; rationale?: string } => {
  const trimmed = line.trim();
  if (!trimmed) {
    return { name: '' };
  }
  const match = trimmed.match(/^(.+?)\s*\(([^()]+)\)\s*$/);
  if (!match) {
    return { name: trimmed };
  }
  const [, rawName = '', rawRationale = ''] = match;
  return {
    name: rawName.trim(),
    rationale: rawRationale.trim(),
  };
};

const extractIdFromLine = (line: string): string => {
  const directMatch = line.match(/\b(?:libId|id)\s*[:=]\s*([A-Za-z0-9._-]+)/i);
  if (directMatch?.[1]) {
    return directMatch[1];
  }
  const tokenMatch = line.match(/^[A-Za-z0-9._-]+/);
  return tokenMatch?.[0] ?? '';
};

const maybeEnumMatch = (value: unknown, schema: unknown): unknown => {
  const record = toRecord(schema);
  const enumValues = Array.isArray(record?.enum) ? record.enum : null;
  if (!enumValues || enumValues.length === 0) {
    return value;
  }
  if (enumValues.includes(value)) {
    return value;
  }
  if (typeof value !== 'string') {
    return value;
  }
  const lowered = value.toLowerCase();
  const exact = enumValues.find((entry) => typeof entry === 'string' && entry.toLowerCase() === lowered);
  if (exact) {
    return exact;
  }
  const embedded = enumValues.find(
    (entry) => typeof entry === 'string' && lowered.includes((entry as string).toLowerCase())
  );
  return embedded ?? value;
};

const coerceDynamicToolArgumentValue = (
  value: unknown,
  schema: unknown,
  depth = 0
): unknown => {
  if (depth > MAX_TOOL_COERCION_DEPTH) {
    return value;
  }

  const selectedSchema = pickSchemaVariant(schema);
  const selectedRecord = toRecord(selectedSchema);
  const selectedType = extractSchemaType(selectedSchema);

  if (!selectedType) {
    return maybeEnumMatch(value, selectedSchema);
  }

  if (selectedType === 'object') {
    const properties = toRecord(selectedRecord?.properties) ?? {};
    let source = value;
    if (typeof source === 'string') {
      const parsed = parseJsonString(source);
      if (parsed !== undefined) {
        source = parsed;
      }
    }

    let sourceRecord = toRecord(source);
    if (!sourceRecord) {
      sourceRecord = {};
      if (typeof source === 'string' && source.trim().length > 0) {
        const line = source.trim();
        if ('name' in properties) {
          const parsed = parseNameAndRationale(line);
          if (parsed.name) {
            sourceRecord.name = parsed.name;
          }
          if (parsed.rationale && 'rationale' in properties) {
            sourceRecord.rationale = parsed.rationale;
          }
        }
        if (!sourceRecord.id && 'id' in properties) {
          const parsedId = extractIdFromLine(line);
          if (parsedId) {
            sourceRecord.id = parsedId;
          }
        }
        if (!sourceRecord.label && 'label' in properties && !('name' in properties)) {
          sourceRecord.label = line;
        }
        if (!sourceRecord.rationale && 'rationale' in properties && !('name' in properties)) {
          sourceRecord.rationale = line;
        }
      }
    }

    const coerced: Record<string, unknown> = {};
    Object.entries(properties).forEach(([key, propertySchema]) => {
      if (!(key in sourceRecord!)) {
        return;
      }
      coerced[key] = coerceDynamicToolArgumentValue(sourceRecord![key], propertySchema, depth + 1);
    });
    return coerced;
  }

  if (selectedType === 'array') {
    const itemSchema = selectedRecord?.items;
    let source = value;
    if (typeof source === 'string') {
      const parsed = parseJsonString(source);
      if (parsed !== undefined) {
        source = parsed;
      } else {
        source = splitStructuredLines(source);
      }
    }
    if (!Array.isArray(source)) {
      return [];
    }

    return source
      .map((entry) => coerceDynamicToolArgumentValue(entry, itemSchema, depth + 1))
      .filter((entry) => {
        if (entry == null) {
          return false;
        }
        if (typeof entry === 'string') {
          return entry.trim().length > 0;
        }
        if (Array.isArray(entry)) {
          return entry.length > 0;
        }
        if (typeof entry === 'object') {
          return Object.keys(entry as Record<string, unknown>).length > 0;
        }
        return true;
      });
  }

  if (selectedType === 'string') {
    if (typeof value === 'string') {
      return maybeEnumMatch(value, selectedSchema);
    }
    if (value == null) {
      return '';
    }
    if (typeof value === 'number' || typeof value === 'boolean') {
      return maybeEnumMatch(String(value), selectedSchema);
    }
    return maybeEnumMatch(safeJsonStringify(value), selectedSchema);
  }

  if (selectedType === 'number' || selectedType === 'integer') {
    if (typeof value === 'number' && Number.isFinite(value)) {
      return selectedType === 'integer' ? Math.trunc(value) : value;
    }
    if (typeof value === 'string') {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) {
        return selectedType === 'integer' ? Math.trunc(parsed) : parsed;
      }
    }
    return value;
  }

  if (selectedType === 'boolean') {
    if (typeof value === 'boolean') {
      return value;
    }
    if (typeof value === 'string') {
      const lowered = value.trim().toLowerCase();
      if (lowered === 'true' || lowered === 'yes') {
        return true;
      }
      if (lowered === 'false' || lowered === 'no') {
        return false;
      }
    }
    return value;
  }

  return maybeEnumMatch(value, selectedSchema);
};

function mapApprovalMode(mode?: ApprovalMode): ProtocolApprovalPolicy {
  const validModes: ProtocolApprovalPolicy[] = ['never', 'on-request', 'on-failure', 'untrusted'];
  const normalized = mode?.toLowerCase() ?? 'on-request';
  return validModes.includes(normalized as ProtocolApprovalPolicy)
    ? (normalized as ProtocolApprovalPolicy)
    : 'on-request';
}

function mapSandboxMode(mode?: SandboxMode): ProtocolSandboxMode {
  const validModes: ProtocolSandboxMode[] = ['read-only', 'workspace-write', 'danger-full-access'];
  const normalized = mode?.toLowerCase() ?? 'workspace-write';
  if (normalized === 'full-access') return 'danger-full-access';
  return validModes.includes(normalized as ProtocolSandboxMode)
    ? (normalized as ProtocolSandboxMode)
    : 'workspace-write';
}

function toSandboxPolicy(mode: ProtocolSandboxMode): ProtocolSandboxPolicy {
  switch (mode) {
    case 'read-only':
      return { type: 'readOnly' };
    case 'workspace-write':
      return { type: 'workspaceWrite' };
    case 'danger-full-access':
      return { type: 'dangerFullAccess' };
  }
}

function mapReasoningEffort(effort?: ReasoningEffort): TurnStartParams['effort'] {
  if (!effort || effort === 'none') return undefined;
  return effort;
}

function buildUnsupportedWarnings(options: LanguageModelV3CallOptions): SharedV3Warning[] {
  const warnings: SharedV3Warning[] = [];
  const add = (value: unknown, feature: string) => {
    if (value !== undefined) {
      warnings.push({
        type: 'unsupported',
        feature,
        details: `Codex app-server does not support ${feature}; it will be ignored.`,
      });
    }
  };

  add(options.maxOutputTokens, 'maxOutputTokens');
  add(options.temperature, 'temperature');
  add(options.topP, 'topP');
  add(options.topK, 'topK');
  add(options.presencePenalty, 'presencePenalty');
  add(options.frequencyPenalty, 'frequencyPenalty');
  add(options.stopSequences?.length ? options.stopSequences : undefined, 'stopSequences');
  add((options as { seed?: unknown }).seed, 'seed');

  return warnings;
}

function buildDeveloperInstructions(
  settings: CodexAppServerSettings,
  systemPrompt?: string,
  toolChoiceInstruction?: string
): string | undefined {
  const parts = [settings.baseInstructions, systemPrompt, toolChoiceInstruction].filter(Boolean) as string[];
  return parts.length ? parts.join('\n\n') : undefined;
}

function buildDynamicToolBridgeConfig(
  options: LanguageModelV3CallOptions,
  warnings: SharedV3Warning[]
): DynamicToolBridgeConfig {
  const tools = options.tools ?? [];
  const functionTools: DynamicToolSpec[] = [];
  const handoffToolNames = new Set<string>();

  for (const tool of tools) {
    if (tool.type === 'function') {
      const description = tool.description ?? '';
      const looksLikeHandoff = tool.name.startsWith('transfer_to_')
        || tool.name.startsWith('handoff_to_')
        || /\bhandoff\b/i.test(description);
      if (looksLikeHandoff) {
        handoffToolNames.add(tool.name);
      }
      functionTools.push({
        name: tool.name,
        description: description || `Dynamic tool: ${tool.name}`,
        inputSchema: tool.inputSchema,
      });
      continue;
    }

    warnings.push({
      type: 'unsupported',
      feature: 'tools',
      details: `Provider tool "${tool.name}" is not supported; only function tools are supported.`,
    });
  }

  const toolChoice = options.toolChoice;
  if (!toolChoice) {
    return {
      dynamicTools: functionTools.length ? functionTools : undefined,
      handoffToolNames: handoffToolNames.size > 0 ? Array.from(handoffToolNames) : undefined,
    };
  }

  if (toolChoice.type === 'none') {
    return {
      dynamicTools: undefined,
      toolChoiceInstruction: 'Do not call any tools.',
      handoffToolNames: handoffToolNames.size > 0 ? Array.from(handoffToolNames) : undefined,
    };
  }

  if (!functionTools.length) {
    throw new Error('toolChoice was set but no function tools were provided.');
  }

  if (toolChoice.type === 'required') {
    return {
      dynamicTools: functionTools,
      toolChoiceInstruction:
        'Tool usage is required. You must call one of the provided tools before the final response.',
      handoffToolNames: handoffToolNames.size > 0 ? Array.from(handoffToolNames) : undefined,
    };
  }

  if (toolChoice.type === 'tool') {
    const selected = functionTools.find((tool) => tool.name === toolChoice.toolName);
    if (!selected) {
      throw new Error(`toolChoice requested "${toolChoice.toolName}" but that tool was not provided.`);
    }
    return {
      dynamicTools: [selected],
      toolChoiceInstruction: `Tool usage is required. You must call "${selected.name}" before the final response.`,
      handoffToolNames: handoffToolNames.has(selected.name) ? [selected.name] : undefined,
    };
  }

  return {
    dynamicTools: functionTools,
    handoffToolNames: handoffToolNames.size > 0 ? Array.from(handoffToolNames) : undefined,
  };
}

/**
 * LanguageModelV3 implementation for Codex App Server
 */
export class CodexAppServerLanguageModel implements LanguageModelV3 {
  private static nextInstanceId = 1;

  readonly specificationVersion = 'v3' as const;
  readonly provider = 'codex-app-server';
  readonly supportedUrls: Record<string, RegExp[]> = {};
  readonly defaultObjectGenerationMode = 'json' as const;
  readonly supportsStructuredOutputs = true;
  readonly supportsImageUrls = true;

  private client: AppServerClient | null = null;
  private currentSession: SessionImpl | null = null;
  private pendingDynamicTurn: PendingDynamicTurn | null = null;
  private activeSdkServers: SdkMcpServer[] = [];
  private readonly instanceId = CodexAppServerLanguageModel.nextInstanceId++;

  constructor(
    public readonly modelId: CodexModelId,
    private settings: CodexAppServerSettings
  ) {}

  private getClient(): AppServerClient {
    if (!this.client) {
      this.client = new AppServerClient(this.settings);
    }
    return this.client;
  }

  async doGenerate(
    options: LanguageModelV3CallOptions
  ): Promise<Awaited<ReturnType<LanguageModelV3['doGenerate']>>> {
    const { stream } = await this.doStream(options);
    const reader = stream.getReader();
    let text = '';
    const toolCalls: LanguageModelV3ToolCall[] = [];
    const toolResults: LanguageModelV3ToolResult[] = [];
    const toolApprovals: LanguageModelV3ToolApprovalRequest[] = [];
    let finishReason: Awaited<ReturnType<LanguageModelV3['doGenerate']>>['finishReason'] = {
      unified: 'other',
      raw: undefined,
    };
    let usage = createUsage();
    const warnings: SharedV3Warning[] = [];

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      if (value.type === 'text-delta') {
        text += value.delta;
      } else if (value.type === 'tool-call') {
        toolCalls.push(value);
      } else if (value.type === 'tool-result') {
        toolResults.push(value);
      } else if (value.type === 'tool-approval-request') {
        toolApprovals.push(value);
      } else if (value.type === 'stream-start') {
        warnings.push(...value.warnings);
      } else if (value.type === 'finish') {
        finishReason = value.finishReason;
        usage = value.usage;
      }
    }

    const content: LanguageModelV3Content[] = [
      ...(text ? [{ type: 'text', text } satisfies LanguageModelV3Content] : []),
      ...toolCalls,
      ...toolResults,
      ...toolApprovals,
    ];

    return {
      content,
      finishReason,
      usage,
      warnings,
      response: {
        id: randomUUID(),
        timestamp: new Date(),
        modelId: this.modelId,
      },
    };
  }

  async doStream(
    options: LanguageModelV3CallOptions
  ): Promise<{
    stream: ReadableStream<LanguageModelV3StreamPart>;
    request?: { body?: unknown };
    response?: { headers?: Record<string, string> };
  }> {
    const client = this.getClient();

    const providerOptions = await parseProviderOptions<CodexAppServerProviderOptions>({
      provider: this.provider,
      providerOptions: options.providerOptions,
      schema: providerOptionsSchema,
    });
    const mergedSettings = mergeSettings(this.settings, providerOptions);
    const baseThreadMode = mergedSettings.threadMode ?? DEFAULT_THREAD_MODE;

    // Resolve SDK MCP servers (starts their HTTP servers)
    const { resolved: resolvedMcpServers, sdkServers } = await resolveSdkMcpServers(
      mergedSettings.mcpServers
    );
    // Track SDK servers for cleanup
    this.activeSdkServers = [...this.activeSdkServers.filter((s) => !sdkServers.includes(s)), ...sdkServers];

    // Create effective settings with resolved MCP config
    const effectiveSettings: CodexAppServerSettings = {
      ...mergedSettings,
      mcpServers: resolvedMcpServers,
    };

    const warnings: SharedV3Warning[] = [...buildUnsupportedWarnings(options)];
    const dynamicToolBridge = buildDynamicToolBridgeConfig(options, warnings);
    const allowedDynamicToolNames = new Set(
      (dynamicToolBridge.dynamicTools ?? []).map((tool) => tool.name)
    );
    const handoffDynamicToolNames = new Set(dynamicToolBridge.handoffToolNames ?? []);
    const dynamicToolSchemaByName = new Map(
      (dynamicToolBridge.dynamicTools ?? []).map((tool) => [tool.name, tool.inputSchema])
    );
    if (this.settings.verbose) {
      const requestedTools = (options.tools ?? [])
        .map((tool) => `${tool.type}:${tool.name}`)
        .join(', ');
      const bridgedTools = Array.from(allowedDynamicToolNames).join(', ');
      // eslint-disable-next-line no-console
      console.debug(
        `[codex-app-server] instance=${this.instanceId} pending=${this.pendingDynamicTurn ? 'yes' : 'no'} bridge tools requested=${requestedTools || 'none'} bridged=${bridgedTools || 'none'}`
      );
    }

    const promptToolResults = extractPromptToolResults(options.prompt);
    const promptToolResultByCallId = new Map(promptToolResults.map((result) => [result.toolCallId, result]));

    let threadMode = baseThreadMode;
    let threadId = '';
    let turnId = '';
    let session: SessionImpl;
    let tempFiles: string[] = [];
    const pendingToolResponses: Array<{ requestId: RequestId; response: DynamicToolCallResponse }> = [];

    const pendingDynamicTurn = this.pendingDynamicTurn;
    const hasMatchingToolSet = (pendingTurn: PendingDynamicTurn): boolean => {
      const pendingToolNames = new Set(pendingTurn.toolNames ?? []);
      if (pendingToolNames.size !== allowedDynamicToolNames.size) {
        return false;
      }
      for (const toolName of pendingToolNames) {
        if (!allowedDynamicToolNames.has(toolName)) {
          return false;
        }
      }
      return true;
    };

    const collectPendingToolResponses = (pendingTurn: PendingDynamicTurn) => {
      const missingToolResults: string[] = [];
      for (const [callId, pendingCall] of pendingTurn.pendingCalls) {
        const result = promptToolResultByCallId.get(callId);
        if (!result) {
          missingToolResults.push(callId);
          continue;
        }
        pendingToolResponses.push({
          requestId: pendingCall.requestId,
          response: {
            success: result.success,
            output: result.output,
          },
        });
        pendingTurn.pendingCalls.delete(callId);
      }
      if (missingToolResults.length) {
        throw new Error(
          `Missing tool results for pending Codex tool calls: ${missingToolResults.join(', ')}.`
        );
      }
    };

    let reusePendingTurn = false;
    if (pendingDynamicTurn) {
      collectPendingToolResponses(pendingDynamicTurn);
      if (hasMatchingToolSet(pendingDynamicTurn)) {
        threadMode = pendingDynamicTurn.threadMode;
        threadId = pendingDynamicTurn.threadId;
        turnId = pendingDynamicTurn.turnId;
        session = pendingDynamicTurn.session;
        reusePendingTurn = true;
      } else {
        if (this.settings.verbose) {
          // eslint-disable-next-line no-console
          console.debug(
            `[codex-app-server] instance=${this.instanceId} pending tool set changed; flushing ${pendingToolResponses.length} responses and starting a fresh turn`
          );
        }
        for (const pendingResponse of pendingToolResponses) {
          client.respondSuccess(pendingResponse.requestId, pendingResponse.response);
        }
        pendingToolResponses.length = 0;
        try {
          await pendingDynamicTurn.session.interrupt();
        } catch {
          // Ignore interrupt errors
        }
        this.pendingDynamicTurn = null;
      }
    }

    if (!reusePendingTurn) {
      const { inputs, systemPrompt, warnings: promptWarnings, tempFiles: convertedTempFiles } = convertPrompt(
        options.prompt,
        threadMode
      );
      tempFiles = convertedTempFiles;
      warnings.push(...promptWarnings);

      const willReuseThread =
        threadMode !== 'stateless' && (effectiveSettings.resume || this.currentSession?.threadId);
      if (willReuseThread && systemPrompt) {
        warnings.push({
          type: 'other',
          message: 'System prompt is ignored when reusing an existing thread.',
        });
      }
      if (willReuseThread && dynamicToolBridge.dynamicTools?.length) {
        warnings.push({
          type: 'other',
          message:
            'Dynamic tool definitions are ignored when reusing an existing thread. Start a new thread to update tools.',
        });
      }

      const outputSchema =
        options.responseFormat?.type === 'json'
          ? (options.responseFormat.schema as Record<string, unknown> | undefined)
          : undefined;

      try {
        if (threadMode === 'stateless') {
          const threadResult = await client.startThread({
            model: this.modelId,
            cwd: effectiveSettings.cwd,
            approvalPolicy: mapApprovalMode(effectiveSettings.approvalMode),
            sandbox: mapSandboxMode(effectiveSettings.sandboxMode),
            developerInstructions: buildDeveloperInstructions(
              effectiveSettings,
              systemPrompt,
              dynamicToolBridge.toolChoiceInstruction
            ),
            dynamicTools: dynamicToolBridge.dynamicTools,
            experimentalRawEvents: true,
            config: buildConfigOverrides(effectiveSettings),
          });
          threadId = threadResult.thread.id;
        } else if (effectiveSettings.resume) {
          const resumeResult = await client.resumeThread({
            threadId: effectiveSettings.resume,
          });
          threadId = resumeResult.thread.id;
        } else if (this.currentSession?.threadId) {
          threadId = this.currentSession.threadId;
        } else {
          const threadResult = await client.startThread({
            model: this.modelId,
            cwd: effectiveSettings.cwd,
            approvalPolicy: mapApprovalMode(effectiveSettings.approvalMode),
            sandbox: mapSandboxMode(effectiveSettings.sandboxMode),
            developerInstructions: buildDeveloperInstructions(
              effectiveSettings,
              systemPrompt,
              dynamicToolBridge.toolChoiceInstruction
            ),
            dynamicTools: dynamicToolBridge.dynamicTools,
            experimentalRawEvents: true,
            config: buildConfigOverrides(effectiveSettings),
          });
          threadId = threadResult.thread.id;
        }

        session = new SessionImpl(client, threadId);
        this.currentSession = session;
        this.settings.onSessionCreated?.(session);

        const turnParams: TurnStartParams = {
          threadId,
          input: inputs,
          cwd: effectiveSettings.cwd,
          approvalPolicy: mapApprovalMode(effectiveSettings.approvalMode),
          sandboxPolicy: toSandboxPolicy(mapSandboxMode(effectiveSettings.sandboxMode)),
          model: this.modelId,
        };

        const effort = mapReasoningEffort(effectiveSettings.reasoningEffort);
        if (effort) turnParams.effort = effort;
        if (outputSchema) turnParams.outputSchema = outputSchema;

        const turnResult = await client.startTurn(turnParams);
        turnId = String(turnResult.turn.id);
        session._setTurnId(turnId);
      } catch (error) {
        cleanupTempFiles(tempFiles);
        throw error;
      }
    }

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        const emitter = new StreamEmitter(controller, {
          threadId,
          turnId,
          modelId: this.modelId,
          includeRawChunks: options.includeRawChunks,
        });

        emitter.emitStreamStart(warnings);

        let closed = false;
        const cleanup = (preserveSession = false) => {
          cleanupTempFiles(tempFiles);
          if (!preserveSession && threadMode === 'stateless') {
            this.currentSession = null;
          }
        };

        const router = new NotificationRouter(client, emitter, {
          threadId,
          turnId,
          onTurnCompleted: (status, error) => {
            if (closed) return;
            closed = true;
            session._setInactive();
            emitter.emitFinish(status, error);
            emitter.close();
            router.unsubscribe();
            unsubscribeToolCallRequest();
            if (this.pendingDynamicTurn?.threadId === threadId && this.pendingDynamicTurn?.turnId === turnId) {
              this.pendingDynamicTurn = null;
            }
            cleanup();
          },
        });

        const unsubscribeToolCallRequest = client.onRequest('item/tool/call', (request) => {
          const params = request.params as DynamicToolCallParams | undefined;
          if (!params) {
            client.respondError(request.id, -32602, 'Missing params for item/tool/call');
            return;
          }
          if (String(params.threadId) !== threadId || String(params.turnId) !== turnId) {
            client.respondError(
              request.id,
              -32001,
              `Unexpected item/tool/call request for ${params.threadId}/${params.turnId}; active turn is ${threadId}/${turnId}.`
            );
            return;
          }

          const callId = String(params.callId);
          const toolName = String(params.tool);
          const schema = dynamicToolSchemaByName.get(toolName);
          const normalizedArguments = coerceDynamicToolArgumentValue(params.arguments, schema);
          const input = safeJsonStringify(normalizedArguments);
          if (this.settings.verbose) {
            const rawInput = safeJsonStringify(params.arguments);
            // eslint-disable-next-line no-console
            console.debug(
              `[codex-app-server] item/tool/call tool=${toolName} callId=${callId} allowed=${allowedDynamicToolNames.has(
                toolName
              )} handoff=${handoffDynamicToolNames.has(toolName)} allowedTools=${Array.from(allowedDynamicToolNames).join(',') || 'none'}${
                rawInput !== input ? ` normalizedInput=${input}` : ''
              }`
            );
          }

          if (allowedDynamicToolNames.size === 0 || !allowedDynamicToolNames.has(toolName)) {
            client.respondSuccess(request.id, {
              success: false,
              output: `Tool "${toolName}" is not available for this call.`,
            });
            return;
          }

          const isHandoffTool = handoffDynamicToolNames.has(toolName);
          if (!isHandoffTool) {
            const pending = this.pendingDynamicTurn ?? {
              threadId,
              turnId,
              session,
              threadMode,
              toolNames: Array.from(allowedDynamicToolNames),
              pendingCalls: new Map<string, PendingDynamicToolCall>(),
            };
            pending.pendingCalls.set(callId, {
              requestId: request.id,
              callId,
              toolName,
              input,
            });
            this.pendingDynamicTurn = pending;
          }

          emitter.emitToolInput(callId, toolName, input, false, false);
          emitter.emitToolCall(callId, toolName, input, false, false);

          if (!closed) {
            closed = true;
            emitter.emitFinish('tool-calls');
            emitter.close();
            router.unsubscribe();
            unsubscribeToolCallRequest();
            cleanup(true);
          }
        });

        router.subscribe();
        for (const pendingResponse of pendingToolResponses) {
          client.respondSuccess(pendingResponse.requestId, pendingResponse.response);
        }

        options.abortSignal?.addEventListener('abort', async () => {
          const activePendingTurn = this.pendingDynamicTurn;
          if (activePendingTurn?.threadId === threadId && activePendingTurn.turnId === turnId) {
            for (const pendingCall of activePendingTurn.pendingCalls.values()) {
              client.respondSuccess(pendingCall.requestId, {
                success: false,
                output: 'aborted by client',
              });
            }
            this.pendingDynamicTurn = null;
          }

          try {
            await session.interrupt();
          } catch {
            // Ignore interrupt errors
          }
          router.unsubscribe();
          unsubscribeToolCallRequest();
          if (!closed) {
            closed = true;
            emitter.emitFinish('interrupted');
            emitter.close();
          }
          cleanup();
        });
      },
      cancel: () => {},
    });

    return { stream };
  }

  getSession(): SessionImpl | null {
    return this.currentSession;
  }

  dispose(): void {
    this.client?.dispose();
    this.client = null;
    this.currentSession = null;
    this.pendingDynamicTurn = null;
    // Stop SDK MCP servers
    stopSdkMcpServers(this.activeSdkServers).catch(() => {
      // Ignore cleanup errors
    });
    this.activeSdkServers = [];
  }
}

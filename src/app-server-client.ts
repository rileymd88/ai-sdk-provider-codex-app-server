/**
 * AppServerClient - manages the codex app-server process and JSON-RPC communication
 */

import { spawn, type ChildProcess } from 'node:child_process';
import { createInterface } from 'node:readline';
import { randomUUID } from 'node:crypto';
import type {
  JSONRPCRequest,
  JSONRPCServerRequest,
  JSONRPCResponse,
  JSONRPCError,
  JSONRPCNotification,
  RequestId,
  InitializeParams,
  InitializeResult,
  ThreadStartParams,
  ThreadStartResult,
  ThreadResumeParams,
  TurnStartParams,
  TurnStartResult,
  TurnInterruptParams,
  ModelListParams,
  ModelListResult,
} from './protocol/index.js';
import type { CodexAppServerSettings, Logger } from './types/index.js';

type PendingRequest = {
  resolve: (result: unknown) => void;
  reject: (error: Error) => void;
  timeout: ReturnType<typeof setTimeout>;
};

type NotificationHandler = (params: unknown) => void;
type RequestHandler = (request: JSONRPCServerRequest) => void | Promise<void>;

const DEFAULT_REQUEST_TIMEOUT = 60_000; // 60 seconds

/**
 * Client for communicating with the codex app-server process
 */
export class AppServerClient {
  private process: ChildProcess | null = null;
  private pendingRequests = new Map<string | number, PendingRequest>();
  private notificationHandlers = new Map<string, Set<NotificationHandler>>();
  private requestHandlers = new Map<string, Set<RequestHandler>>();
  private initialized = false;
  private starting: Promise<void> | null = null;
  private logger: Logger;

  constructor(private settings: CodexAppServerSettings) {
    this.logger = this.createLogger();
  }

  private resolveCodexCommand(): { cmd: string; args: string[] } {
    const codexPath = this.settings.codexPath ?? 'codex';
    const lower = codexPath.toLowerCase();
    if (lower.endsWith('.js') || lower.endsWith('.mjs') || lower.endsWith('.cjs')) {
      return { cmd: process.execPath, args: [codexPath] };
    }
    return { cmd: codexPath, args: [] };
  }

  private createLogger(): Logger {
    if (this.settings.logger === false) {
      return {
        debug: () => {},
        info: () => {},
        warn: () => {},
        error: () => {},
      };
    }

    if (this.settings.logger) {
      return this.settings.logger;
    }

    const verbose = this.settings.verbose ?? false;
    return {
      debug: verbose ? (msg) => console.debug(`[codex-app-server] ${msg}`) : () => {},
      info: verbose ? (msg) => console.info(`[codex-app-server] ${msg}`) : () => {},
      warn: (msg) => console.warn(`[codex-app-server] ${msg}`),
      error: (msg) => console.error(`[codex-app-server] ${msg}`),
    };
  }

  /**
   * Ensure the app-server process is started and initialized
   */
  async ensureStarted(): Promise<void> {
    if (this.initialized) return;

    if (this.starting) {
      await this.starting;
      return;
    }

    this.starting = this.start();
    await this.starting;
  }

  private async start(): Promise<void> {
    const { cmd, args } = this.resolveCodexCommand();

    this.logger.info(`Starting codex app-server: ${cmd} ${[...args, 'app-server'].join(' ')}`);

    this.process = spawn(cmd, [...args, 'app-server'], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, ...this.settings.env },
      cwd: this.settings.cwd,
    });

    if (!this.process.stdout || !this.process.stdin) {
      throw new Error('Failed to spawn codex app-server: no stdio');
    }

    // Set up line-delimited JSON parsing on stdout
    const rl = createInterface({ input: this.process.stdout });
    rl.on('line', (line) => {
      try {
        const msg = JSON.parse(line) as
          | JSONRPCResponse
          | JSONRPCError
          | JSONRPCNotification
          | JSONRPCServerRequest;
        this.handleMessage(msg);
      } catch (err) {
        this.logger.error(`Failed to parse JSON line: ${line}`);
      }
    });

    // Capture stderr for debugging
    if (this.process.stderr) {
      const stderrRl = createInterface({ input: this.process.stderr });
      stderrRl.on('line', (line) => {
        this.logger.debug(`[stderr] ${line}`);
      });
    }

    // Handle process exit
    this.process.on('exit', (code, signal) => {
      this.logger.info(`codex app-server exited with code ${code}, signal ${signal}`);
      this.cleanup();
    });

    this.process.on('error', (err) => {
      this.logger.error(`codex app-server process error: ${err.message}`);
      this.cleanup();
    });

    // Perform initialization handshake (direct send to avoid recursion)
    const initParams: InitializeParams = {
      clientInfo: {
        name: 'ai-sdk-provider-codex-app-server',
        title: 'AI SDK Codex App Server Provider',
        version: '1.0.0',
      },
      experimentalCapabilities: {
        dynamicToolCall: true,
      },
    };

    await this.sendRequest<InitializeResult>('initialize', initParams);
    this.notify('initialized', {});
    this.initialized = true;

    this.logger.info('codex app-server initialized');
  }

  /**
   * Send a request without checking ensureStarted (for internal use during init)
   */
  private sendRequest<T>(method: string, params?: unknown, timeoutMs = DEFAULT_REQUEST_TIMEOUT): Promise<T> {
    const id = randomUUID();
    const message: JSONRPCRequest = { id, method };
    if (params !== undefined) {
      message.params = params as Record<string, unknown>;
    }

    this.logger.debug(`Request ${id}: ${method}`);

    return new Promise<T>((resolve, reject) => {
      const timeout = setTimeout(() => {
        this.pendingRequests.delete(id);
        reject(new Error(`Request ${method} timed out after ${timeoutMs}ms`));
      }, timeoutMs);

      this.pendingRequests.set(id, { resolve: resolve as (value: unknown) => void, reject, timeout });
      this.send(message);
    });
  }

  private cleanup(): void {
    this.initialized = false;
    this.starting = null;
    this.process = null;

    // Reject all pending requests
    for (const [id, pending] of this.pendingRequests) {
      clearTimeout(pending.timeout);
      pending.reject(new Error('App server connection closed'));
      this.pendingRequests.delete(id);
    }
  }

  /**
   * Send a JSON-RPC request and wait for response
   */
  async request<T>(method: string, params?: unknown, timeoutMs = DEFAULT_REQUEST_TIMEOUT): Promise<T> {
    await this.ensureStarted();
    return this.sendRequest<T>(method, params, timeoutMs);
  }

  /**
   * Send a JSON-RPC notification (no response expected)
   */
  notify(method: string, params?: unknown): void {
    if (!this.process?.stdin) {
      this.logger.warn(`Cannot send notification ${method}: process not started`);
      return;
    }

    const message: JSONRPCNotification = { method };
    if (params !== undefined) {
      message.params = params as Record<string, unknown>;
    }

    this.logger.debug(`Notification: ${method}`);
    this.send(message);
  }

  private send(message: JSONRPCRequest | JSONRPCNotification | JSONRPCResponse | JSONRPCError): void {
    if (!this.process?.stdin) {
      throw new Error('Cannot send: process not started');
    }

    const line = JSON.stringify(message) + '\n';
    this.process.stdin.write(line);
  }

  private handleMessage(
    msg: JSONRPCResponse | JSONRPCError | JSONRPCNotification | JSONRPCServerRequest
  ): void {
    if ('method' in msg && 'id' in msg && msg.id !== undefined) {
      this.handleServerRequest(msg);
      return;
    }

    if ('id' in msg && msg.id !== undefined) {
      const pending = this.pendingRequests.get(msg.id);
      if (pending) {
        clearTimeout(pending.timeout);
        this.pendingRequests.delete(msg.id);

        if ('error' in msg && msg.error) {
          this.logger.debug(`Response ${msg.id}: error - ${msg.error.message}`);
          pending.reject(new Error(msg.error.message));
        } else if ('result' in msg) {
          this.logger.debug(`Response ${msg.id}: success`);
          pending.resolve(msg.result);
        }
      }
      return;
    }

    if ('method' in msg) {
      this.logger.debug(`Notification received: ${msg.method}`);
      const handlers = this.notificationHandlers.get(msg.method);
      if (handlers) {
        for (const handler of handlers) {
          try {
            handler(msg.params);
          } catch (err) {
            this.logger.error(`Notification handler error for ${msg.method}: ${err}`);
          }
        }
      }
    }
  }

  private handleServerRequest(request: JSONRPCServerRequest): void {
    this.logger.debug(`Server request received: ${request.method} (${request.id})`);
    const handlers = this.requestHandlers.get(request.method);
    if (!handlers || handlers.size === 0) {
      this.respondError(request.id, -32601, `Method not found: ${request.method}`);
      return;
    }

    const iterator = handlers.values().next();
    const handler = iterator.value;
    if (!handler) {
      this.respondError(request.id, -32601, `Method not found: ${request.method}`);
      return;
    }
    Promise.resolve(handler(request)).catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      this.logger.error(`Request handler error for ${request.method}: ${message}`);
      this.respondError(request.id, -32000, message);
    });
  }

  respondSuccess(id: RequestId, result: unknown): void {
    this.send({ id, result });
  }

  respondError(id: RequestId, code: number, message: string, data?: unknown): void {
    this.send({
      id,
      error: {
        code,
        message,
        ...(data === undefined ? {} : { data }),
      },
    });
  }

  /**
   * Subscribe to server notifications
   * @returns Unsubscribe function
   */
  onNotification(method: string, handler: NotificationHandler): () => void {
    if (!this.notificationHandlers.has(method)) {
      this.notificationHandlers.set(method, new Set());
    }
    this.notificationHandlers.get(method)!.add(handler);

    return () => {
      this.notificationHandlers.get(method)?.delete(handler);
    };
  }

  /**
   * Subscribe to server requests (JSON-RPC requests sent by app-server to the client)
   * @returns Unsubscribe function
   */
  onRequest(method: string, handler: RequestHandler): () => void {
    if (!this.requestHandlers.has(method)) {
      this.requestHandlers.set(method, new Set());
    }
    this.requestHandlers.get(method)!.add(handler);

    return () => {
      this.requestHandlers.get(method)?.delete(handler);
    };
  }

  // ============ High-level API Methods ============

  /**
   * Start a new thread
   */
  async startThread(params: ThreadStartParams): Promise<ThreadStartResult> {
    return this.request<ThreadStartResult>('thread/start', params);
  }

  /**
   * Resume an existing thread
   */
  async resumeThread(params: ThreadResumeParams): Promise<ThreadStartResult> {
    return this.request<ThreadStartResult>('thread/resume', params);
  }

  /**
   * Start a turn on a thread
   */
  async startTurn(params: TurnStartParams): Promise<TurnStartResult> {
    return this.request<TurnStartResult>('turn/start', params);
  }

  /**
   * Interrupt an active turn
   */
  async interruptTurn(params: TurnInterruptParams): Promise<void> {
    await this.request<void>('turn/interrupt', params);
  }

  /**
   * List available models
   */
  async listModels(params?: ModelListParams): Promise<ModelListResult> {
    return this.request<ModelListResult>('model/list', params ?? {});
  }

  /**
   * Dispose of the client and kill the process
   */
  dispose(): void {
    if (this.process) {
      this.logger.info('Disposing codex app-server client');
      this.process.kill('SIGTERM');
      this.cleanup();
    }
  }
}

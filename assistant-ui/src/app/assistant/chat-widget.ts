import { Component, ElementRef, effect, inject, signal, viewChild } from '@angular/core';
import { AssistantService, formatSize } from './assistant.service';

@Component({
  selector: 'app-chat-widget',
  templateUrl: './chat-widget.html',
  styleUrl: './chat-widget.css',
})
export class ChatWidget {
  protected readonly assistant = inject(AssistantService);
  protected readonly open = signal(false);
  protected readonly showSettings = signal(false);
  protected readonly dragging = signal(false);
  protected readonly draft = signal('');
  protected readonly formatSize = formatSize;
  protected readonly examples = [
    'How do I change the session timeout?',
    'What does a flashing yellow LED mean?',
    'How do I upgrade the projector software?',
  ];

  private readonly messageList = viewChild<ElementRef<HTMLElement>>('messageList');
  private readonly fileInput = viewChild.required<ElementRef<HTMLInputElement>>('fileInput');
  private dragDepth = 0;

  constructor() {
    // Keep the newest message in view while an answer streams in.
    effect(() => {
      this.assistant.messages();
      const el = this.messageList()?.nativeElement;
      if (el) queueMicrotask(() => (el.scrollTop = el.scrollHeight));
    });
  }

  protected toggle(): void {
    this.open.update((v) => !v);
    if (this.open()) void this.assistant.open();
  }

  protected send(text = this.draft()): void {
    if (!text.trim() || this.assistant.busy()) return;
    this.draft.set('');
    void this.assistant.ask(text);
  }

  protected onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.send();
    }
  }

  protected pickFiles(): void {
    this.fileInput().nativeElement.click();
  }

  protected onPicked(event: Event): void {
    const input = event.target as HTMLInputElement;
    const files = Array.from(input.files ?? []);
    input.value = '';
    if (files.length) void this.assistant.addFiles(files);
    this.showSettings.set(false);
  }

  protected onDragEnter(event: DragEvent): void {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    this.dragDepth++;
    this.dragging.set(true);
  }

  protected onDragOver(event: DragEvent): void {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
  }

  protected onDragLeave(): void {
    this.dragDepth = Math.max(0, this.dragDepth - 1);
    if (!this.dragDepth) this.dragging.set(false);
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    console.debug('[assistant] drop', event.dataTransfer?.files.length ?? 0, 'file(s)');
    this.dragDepth = 0;
    this.dragging.set(false);
    const files = Array.from(event.dataTransfer?.files ?? []);
    if (files.length) void this.assistant.addFiles(files);
    this.showSettings.set(false);
  }

  protected async forget(): Promise<void> {
    this.showSettings.set(false);
    await this.assistant.forgetFiles();
  }

  protected clear(): void {
    this.assistant.clearConversation();
    this.showSettings.set(false);
  }
}

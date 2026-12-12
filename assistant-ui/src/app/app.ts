import { Component } from '@angular/core';
import { ChatWidget } from './assistant/chat-widget';

@Component({
  selector: 'app-root',
  imports: [ChatWidget],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {}

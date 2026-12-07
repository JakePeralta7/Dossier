import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import App from './App';
import './globals.css';

const root = document.getElementById('root');
if (!root) {
  throw new Error('Root element not found');
}

createRoot(root).render(
  <StrictMode>
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <ReactRouterUiProvider>
        <App />
      </ReactRouterUiProvider>
    </BrowserRouter>
  </StrictMode>,
);

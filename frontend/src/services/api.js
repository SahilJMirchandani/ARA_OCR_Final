import axios from 'axios';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');
const api = axios.create({ baseURL: API_BASE_URL });

api.interceptors.response.use(
  (response) => response.data,
  (error) => {
    console.error('API Error:', error);
    return Promise.reject(error);
  }
);

const absoluteApiUrl = (path) => API_BASE_URL + path;

export const apiService = {
  getDashboardStats: () => api.get('/dashboard/stats'),
  getCandidates: (search = '') => api.get('/candidates', { params: { search } }),
  getCandidate: (id) => api.get('/candidates/' + id),
  getCandidateDocuments: (candidateId) => api.get('/candidates/' + candidateId + '/documents'),
  getDocuments: (status = '') => api.get('/documents', { params: { status } }),
  getDocument: (id) => api.get('/documents/' + id),
  getDocumentStatus: (id) => api.get('/documents/' + id + '/status'),
  getDocumentOcr: (id) => api.get('/documents/' + id + '/ocr'),
  getDocumentClassification: (id) => api.get('/documents/' + id + '/classification'),
  classifyDocument: (id) => api.post('/documents/' + id + '/classify'),
  uploadDocument: (file, candidateId) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('candidate_id', candidateId);
    return api.post('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },
  getDocumentImageUrl: (id) => absoluteApiUrl('/documents/' + id + '/image'),
  getProcessedImageUrl: (id) => absoluteApiUrl('/documents/' + id + '/processed-image'),
  getReviewDocuments: () => api.get('/documents/review'),
  syncStorage: () => api.post('/documents/sync'),
  resetScrutiny: () => api.post('/documents/reset'),
  getModelInfo: () => api.get('/model-info'),
  checkHealth: () => api.get('/health'),

  getInstitutesSummary: () => api.get('/institutes/summary'),
  getInstituteCandidates: (instituteCode, stream = '') =>
    api.get('/institutes/' + instituteCode + '/candidates', { params: stream ? { stream } : {} }),
  getInstituteExportCsvUrl: (stream = '', instituteCode = '') => {
    const params = new URLSearchParams();
    if (stream) params.append('stream', stream);
    if (instituteCode) params.append('institute_code', instituteCode);
    const query = params.toString();
    return absoluteApiUrl('/institutes/export-csv' + (query ? '?' + query : ''));
  },

  getPhase2ExportCsvUrl: (docType, stream = '', instituteCode = '') => {
    const params = new URLSearchParams();
    if (stream) params.append('stream', stream);
    if (instituteCode) params.append('institute_code', instituteCode);
    const query = params.toString();
    return absoluteApiUrl('/phase2/export/csv/' + docType + (query ? '?' + query : ''));
  },
  getMasterDossierCsvUrl: (stream = '', instituteCode = '') => {
    const params = new URLSearchParams();
    if (stream) params.append('stream', stream);
    if (instituteCode) params.append('institute_code', instituteCode);
    const query = params.toString();
    return absoluteApiUrl('/phase2/export/master-dossier-csv' + (query ? '?' + query : ''));
  },
  getCandidateValidation: (candidateId) => api.get('/phase2/candidates/' + candidateId + '/validation'),
  getValidationSummary: () => api.get('/phase2/validation/summary'),
  updateDocumentFields: (documentId, fields, markVerified = true, officerNote = null) =>
    api.patch('/phase2/documents/' + documentId + '/fields', {
      fields,
      mark_verified: markVerified,
      officer_note: officerNote,
    }),
  reExtractDocumentFields: (documentId) =>
    api.post('/phase2/documents/' + documentId + '/re-extract'),
};

export const queueService = {
  getQueue: () => {
    try {
      return JSON.parse(localStorage.getItem('ara_scrutiny_queue') || '[]');
    } catch {
      return [];
    }
  },
  isInQueue: (docId) => queueService.getQueue().includes(docId),
  addToQueue: (docId) => {
    const queue = queueService.getQueue();
    if (!queue.includes(docId)) {
      queue.push(docId);
      localStorage.setItem('ara_scrutiny_queue', JSON.stringify(queue));
      window.dispatchEvent(new Event('ara_queue_updated'));
    }
    return queue;
  },
  addAllToQueue: (docIds) => {
    const queue = queueService.getQueue();
    docIds.forEach((id) => {
      if (!queue.includes(id)) queue.push(id);
    });
    localStorage.setItem('ara_scrutiny_queue', JSON.stringify(queue));
    window.dispatchEvent(new Event('ara_queue_updated'));
    return queue;
  },
  removeFromQueue: (docId) => {
    const queue = queueService.getQueue().filter((id) => id !== docId);
    localStorage.setItem('ara_scrutiny_queue', JSON.stringify(queue));
    window.dispatchEvent(new Event('ara_queue_updated'));
    return queue;
  },
  clearQueue: () => {
    localStorage.removeItem('ara_scrutiny_queue');
    window.dispatchEvent(new Event('ara_queue_updated'));
    return [];
  },
};

export const createWebSocketClient = (onMessage) => {
  const backendUrl = new URL(API_BASE_URL, window.location.origin);
  backendUrl.protocol = backendUrl.protocol === 'https:' ? 'wss:' : 'ws:';
  backendUrl.pathname = '/ws/scrutiny';
  backendUrl.search = '';
  backendUrl.hash = '';
  const socketUrl = backendUrl.toString();

  let socket = null;
  let reconnectTimer = null;
  let pingTimer = null;
  let closedExplicitly = false;

  const connect = () => {
    try {
      socket = new WebSocket(socketUrl);
      socket.onopen = () => {
        pingTimer = setInterval(() => {
          if (socket && socket.readyState === WebSocket.OPEN) socket.send('ping');
        }, 25000);
      };
      socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.event !== 'pong' && onMessage) onMessage(data);
        } catch (error) {
          console.debug('WS parse error:', error);
        }
      };
      socket.onclose = () => {
        if (pingTimer) clearInterval(pingTimer);
        if (!closedExplicitly) reconnectTimer = setTimeout(connect, 3000);
      };
      socket.onerror = () => {
        if (socket) {
          try { socket.close(); } catch (_) {}
        }
      };
    } catch (error) {
      if (!closedExplicitly) reconnectTimer = setTimeout(connect, 3000);
    }
  };

  connect();
  return () => {
    closedExplicitly = true;
    if (pingTimer) clearInterval(pingTimer);
    if (reconnectTimer) clearTimeout(reconnectTimer);
    if (socket) socket.close();
  };
};

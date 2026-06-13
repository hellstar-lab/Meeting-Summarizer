/**
 * 🚀 MinuteMakerSDK.js
 * 
 * A complete, standalone SDK for integrating the Minute Maker AI NLP Backend.
 * 
 * Features:
 * - AES-256-CBC Encryption (Compatible with Python Backend)
 * - Automatic IV Management
 * - API Client for Transcription Uploads & Summary Retrieval
 */

export class MinuteMakerSDK {
    /**
     * @param {string} apiBaseUrl - The URL of your Render backend (e.g. https://your-app.onrender.com)
     * @param {string} encryptionKey - Your 32-character secret key.
     * @param {string} apiKey - Your API key for authentication.
     */
    constructor(apiBaseUrl, encryptionKey, apiKey) {
        if (!encryptionKey || encryptionKey.length !== 32) {
            throw new Error("MinuteMakerSDK: encryptionKey must be exactly 32 characters.");
        }

        this.baseUrl = apiBaseUrl.replace(/\/$/, ""); // Remove trailing slash
        this.apiKey = apiKey;
        this.encryptionKey = encryptionKey;

        this.encoder = new TextEncoder();
        this.decoder = new TextDecoder();
        this.keyBuffer = this.encoder.encode(encryptionKey);
    }

    // --- INTERNAL CRYPTO LOGIC ---

    async _getInternalKey() {
        return await window.crypto.subtle.importKey(
            "raw",
            this.keyBuffer,
            { name: "AES-CBC" },
            false,
            ["encrypt", "decrypt"]
        );
    }

    async _encrypt(text) {
        const key = await this._getInternalKey();
        const iv = window.crypto.getRandomValues(new Uint8Array(16));
        const data = this.encoder.encode(text);

        const ciphertext = await window.crypto.subtle.encrypt(
            { name: "AES-CBC", iv: iv },
            key,
            data
        );

        // Combine IV + Ciphertext
        const combined = new Uint8Array(iv.length + ciphertext.byteLength);
        combined.set(iv);
        combined.set(new Uint8Array(ciphertext), iv.length);
        return combined;
    }

    async _decrypt(buffer) {
        const key = await this._getInternalKey();
        const iv = buffer.slice(0, 16);
        const ciphertext = buffer.slice(16);

        const decrypted = await window.crypto.subtle.decrypt(
            { name: "AES-CBC", iv: iv },
            key,
            ciphertext
        );

        return this.decoder.decode(decrypted);
    }

    // --- PUBLIC API METHODS ---

    /**
     * 1. Upload a transcript to be summarized.
     * @param {string} meetingId - A unique ID for the meeting.
     * @param {object|string} transcriptData - The JSON transcript or raw text.
     * @returns {Promise<object>} - The backend response (e.g. jobId).
     */
    async uploadForSummarization(meetingId, transcriptData) {
        const jsonString = typeof transcriptData === 'string' ? transcriptData : JSON.stringify(transcriptData);
        const encryptedBinary = await this._encrypt(jsonString);

        const formData = new FormData();
        formData.append("meeting_id", meetingId);
        formData.append("file", new Blob([encryptedBinary]), `${meetingId}.aes`);

        const response = await fetch(`${this.baseUrl}/nlp-upload`, {
            method: "POST",
            headers: {
                "X-API-Key": this.apiKey
            },
            body: formData
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(`Upload Failed: ${err.detail || response.statusText}`);
        }

        return await response.json();
    }

    /**
     * 2. Poll for the status of a job.
     * @param {string} meetingId 
     */
    async getJobStatus(meetingId) {
        const response = await fetch(`${this.baseUrl}/job-status/${meetingId}`, {
            headers: { "X-API-Key": this.apiKey }
        });

        if (!response.ok) throw new Error("Failed to fetch status.");
        return await response.json();
    }

    /**
     * 3. Fetch and Decrypt the final summary.
     * @param {string} meetingId 
     * @returns {Promise<string>} - The decrypted PDF binary or Markdown string.
     */
    async fetchSummary(meetingId) {
        const response = await fetch(`${this.baseUrl}/get-summary/${meetingId}`, {
            headers: { "X-API-Key": this.apiKey }
        });

        if (!response.ok) throw new Error(`Summary not found or error: ${response.status}`);

        const contentType = response.headers.get("content-type") || "";

        let bytes;
        if (contentType.includes("application/json")) {
            const data = await response.json();
            const base64Blob = data.summary_blob || data.summary_encrypted;
            if (!base64Blob) throw new Error("Summary blob not found in JSON response.");

            const binaryString = window.atob(base64Blob);
            bytes = new Uint8Array(binaryString.length);
            for (let i = 0; i < binaryString.length; i++) {
                bytes[i] = binaryString.charCodeAt(i);
            }
        } else {
            // Assume raw binary (application/octet-stream or similar)
            const buffer = await response.arrayBuffer();
            bytes = new Uint8Array(buffer);
        }

        // Decrypt
        return await this._decrypt(bytes);
    }

    /**
     * Helper to download the decrypted summary as a PDF file.
     */
    downloadPdf(decryptedBuffer, filename = "summary.pdf") {
        const blob = new Blob([decryptedBuffer], { type: 'application/pdf' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        a.click();
        window.URL.revokeObjectURL(url);
    }
}

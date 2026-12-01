"use client";

import { FormEvent, useState } from "react";

const API_BASE_URL =
	process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

type Message = {
	role: "assistant" | "user";
	content: string;
	sources?: Source[];
};

type Source = {
	source?: string | null;
	page?: string | number | null;
	page_label?: string | number | null;
};

type UploadResponse = {
	message?: string;
	filename?: string;
	chunks_created?: number;
	chunks_stored?: number;
};

const initialMessages: Message[] = [
	{
		role: "assistant",
		content: "Upload a PDF, then ask a question about the document.",
	},
];

export default function RagChatPage() {
	const [fileName, setFileName] = useState("");
	const [uploadStatus, setUploadStatus] = useState("");
	const [question, setQuestion] = useState("");
	const [messages, setMessages] = useState<Message[]>(initialMessages);
	const [isSearching, setIsSearching] = useState(false);
	const [threadId] = useState(() => crypto.randomUUID());
	function updateMessageContent(messageIndex: number, content: string) {
		setMessages((currentMessages) =>
			currentMessages.map((message, index) =>
				index === messageIndex ? { ...message, content } : message,
			),
		);
	}

	async function handleFileUpload(file: File) {
		setFileName(file.name);
		setUploadStatus("Uploading and extracting PDF...");

		const formData = new FormData();
		formData.append("file", file);

		try {
			const response = await fetch(`${API_BASE_URL}/documents/upload`, {
				method: "POST",
				body: formData,
			});
			const data = (await response.json().catch(() => ({}))) as UploadResponse & {
				detail?: string;
			};

			if (!response.ok) {
				throw new Error(data.detail ?? data.message ?? "Unable to upload this PDF.");
			}

			setUploadStatus(
				`${data.message ?? "Document uploaded successfully"} (${data.chunks_stored ?? data.chunks_created ?? 0} chunks stored).`,
			);
		} catch (error) {
			const message =
				error instanceof Error ? error.message : "Unable to upload this PDF.";

			setUploadStatus(message);
		}
	}

	async function handleSubmit(event: FormEvent<HTMLFormElement>) {
		event.preventDefault();

		const trimmedQuestion = question.trim();
		if (!trimmedQuestion) {
			return;
		}

		setIsSearching(true);
		setQuestion("");
		const assistantMessageIndex = messages.length + 1;
		setMessages((currentMessages) => [
			...currentMessages,
			{ role: "user", content: trimmedQuestion },
			{ role: "assistant", content: "" },
		]);

		try {
			const response = await fetch(`${API_BASE_URL}/chat`, {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({ question: trimmedQuestion, thread_id: threadId }),
			});

			if (!response.ok) {
				let requestMessage = "Unable to search this document.";
				try {
					const data = (await response.json()) as { detail?: string; message?: string };
					requestMessage = data.detail ?? data.message ?? requestMessage;
				} catch {
					requestMessage = response.statusText || requestMessage;
				}
				throw new Error(requestMessage);
			}
			if (!response.body) {
				throw new Error("The browser did not receive a streaming response.");
			}

			const reader = response.body.getReader();
			const decoder = new TextDecoder();
			let pending = "";
			let streamedReply = "";

			function handleEvent(block: string) {
				let event = "message";
				const dataLines: string[] = [];
				for (const line of block.replace(/\r/g, "").split("\n")) {
					if (line.startsWith("event:")) event = line.slice(6).trim();
					else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
				}
				if (!dataLines.length) return;
				const data = dataLines.join("\n");

				if (event === "sources") {
					const sources = JSON.parse(data) as Source[];
					setMessages((current) => current.map((message, index) =>
						index === assistantMessageIndex ? { ...message, sources } : message,
					));
				} else if (event === "token") {
					let token = data;
					try { token = JSON.parse(data) as string; } catch { /* plain text event */ }
					streamedReply += token;
					updateMessageContent(assistantMessageIndex, streamedReply);
				}
			}

			while (true) {
				const { done, value } = await reader.read();
				pending += decoder.decode(value, { stream: !done });
				let boundary = pending.search(/\r?\n\r?\n/);
				while (boundary !== -1) {
					const delimiter = pending.slice(boundary).match(/^\r?\n\r?\n/)?.[0] ?? "\n\n";
					handleEvent(pending.slice(0, boundary));
					pending = pending.slice(boundary + delimiter.length);
					boundary = pending.search(/\r?\n\r?\n/);
				}
				if (done) break;
			}
			if (pending.trim()) handleEvent(pending);
			if (!streamedReply.trim()) {
				updateMessageContent(assistantMessageIndex, "No answer was returned for this question.");
			}
		} catch (error) {
			const message =
				error instanceof Error ? error.message : "Unable to search this document.";

			console.error("Search API error:", error);
			updateMessageContent(assistantMessageIndex, message);
		} finally {
			setIsSearching(false);
		}
	}

	return (
		<main className="min-h-screen bg-[#f8fafc] px-4 py-6 text-[#111827] sm:px-6">
			<section className="mx-auto flex w-full max-w-4xl flex-col gap-5">
				<header>
					<h1 className="text-2xl font-semibold tracking-normal">
						Document Chat
					</h1>
				</header>

				<section className="rounded-lg border border-[#d8dee8] bg-white p-4 shadow-sm">
					<label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-[#aeb8c8] bg-[#f8fafc] px-4 py-8 text-center transition hover:border-[#64748b] hover:bg-[#f1f5f9]">
						<span className="text-sm font-semibold text-[#111827]">
							Upload PDF
						</span>
						<span className="mt-1 text-sm text-[#64748b]">
							Choose a file from your device
						</span>
						<input
							className="sr-only"
							type="file"
							accept="application/pdf"
							onChange={(event) => {
								const selectedFile = event.target.files?.[0];
								if (selectedFile) {
									handleFileUpload(selectedFile);
								}
							}}
						/>
					</label>

					<p className="mt-3 truncate text-sm text-[#475569]">
						{fileName ? `Selected: ${fileName}` : "No file selected"}
					</p>
					{uploadStatus ? (
						<p className="mt-2 text-sm text-[#475569]">{uploadStatus}</p>
					) : null}
				</section>

				<section className="flex min-h-[560px] flex-col rounded-lg border border-[#d8dee8] bg-white shadow-sm">
					<div className="flex-1 space-y-4 overflow-y-auto p-4">
						{messages.map((message, index) => (
							<div
								key={`${message.role}-${index}`}
								className={`flex ${
									message.role === "user" ? "justify-end" : "justify-start"
								}`}
							>
								<div
									className={`max-w-[min(720px,88%)] whitespace-pre-wrap rounded-lg px-4 py-3 text-sm leading-6 ${
										message.role === "user"
											? "bg-[#111827] text-white"
											: "bg-[#f1f5f9] text-[#1f2937]"
									}`}
								>
									{message.content || "Thinking..."}
									{message.sources?.length ? (
										<div className="mt-3 border-t border-[#cbd5e1] pt-2 text-xs text-[#475569]">
											<p className="mb-1 font-semibold">Sources</p>
											<ul className="space-y-1">
												{message.sources.map((source, sourceIndex) => (
													<li key={`${source.source ?? "source"}-${source.page_label ?? source.page ?? "page"}-${sourceIndex}`}>
														{source.source ?? "Unknown source"}{" · "}Page {source.page_label ?? source.page ?? "Unknown"}
													</li>
												))}
											</ul>
										</div>
									) : null}
								</div>
							</div>
						))}
					</div>

					<form
						className="border-t border-[#e2e8f0] p-4"
						onSubmit={handleSubmit}
					>
						<div className="flex flex-col gap-3 rounded-lg border border-[#cbd5e1] bg-[#f8fafc] p-3 sm:flex-row">
							<textarea
								className="min-h-20 flex-1 resize-none bg-transparent text-sm leading-6 text-[#111827] outline-none placeholder:text-[#64748b]"
								onChange={(event) => setQuestion(event.target.value)}
								placeholder="Ask a question about the uploaded PDF..."
								value={question}
							/>
							<button
								className="h-11 rounded-md bg-[#111827] px-5 text-sm font-semibold text-white transition hover:bg-[#374151] disabled:cursor-not-allowed disabled:bg-[#94a3b8]"
								disabled={!question.trim() || isSearching}
								type="submit"
							>
								{isSearching ? "Searching" : "Send"}
							</button>
						</div>
					</form>
				</section>
			</section>
		</main>
	);
}

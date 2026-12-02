import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .config import Configuration, get_configuration
from .rag import RagEngine
from .store import KnowledgeBase

CONFIGURATION: Configuration = get_configuration()


class Application(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("RAG Local -- Ollama + ChromaDB")
        self.geometry("1200x800")
        self.minsize(800, 480)

        self.__knowledge: KnowledgeBase = KnowledgeBase(configuration=CONFIGURATION)
        self.__rag_engine: RagEngine = RagEngine(self.__knowledge)
        self.__events: queue.Queue = queue.Queue()
        self.__documents_ids: list[str] = []
        self.__is_busy: bool = False

        self.__build_ui()
        self.__refresh_documents()
        self.after(50, self.__poll_events)

    # ------------------------------------------------------------------ #
    # Interface
    # ------------------------------------------------------------------ #

    def __build_ui(self) -> None:
        # Status bar first so it always keeps its place at the bottom.
        self.__status = tk.StringVar(value="Prêt.")
        ttk.Label(
            self, textvariable=self.__status, relief=tk.SUNKEN, anchor="w"
        ).pack(fill=tk.X, side=tk.BOTTOM)

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # --- Left panel: indexed documents ---
        left_panel = ttk.Frame(paned, padding=4)
        paned.add(left_panel, weight=1)

        ttk.Label(
            left_panel, text="Documents indexés", font=("", 11, "bold")
        ).pack(anchor="w")

        self.__listbox = tk.Listbox(
            left_panel, selectmode=tk.EXTENDED, activestyle="none"
        )
        self.__listbox.pack(fill=tk.BOTH, expand=True, pady=6)

        buttons = ttk.Frame(left_panel)
        buttons.pack(fill=tk.X)
        self.__add_button = ttk.Button(
            buttons, text="Ajouter...", command=self.__add_documents
        )
        self.__add_button.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.__delete_button = ttk.Button(
            buttons, text="Supprimer", command=self.__delete_selected_documents
        )
        self.__delete_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(6, 0))

        # --- Right panel: chat ---
        right_panel = ttk.Frame(paned, padding=4)
        paned.add(right_panel, weight=3)

        self.__chat = scrolledtext.ScrolledText(
            right_panel, wrap=tk.WORD, state=tk.DISABLED, font=("", 11)
        )
        self.__chat.pack(fill=tk.BOTH, expand=True)
        self.__chat.tag_config("user", foreground="#1a5fb4", font=("", 11, "bold"))
        self.__chat.tag_config("bot", foreground="#222222")
        self.__chat.tag_config("src", foreground="#777777", font=("", 9, "italic"))
        self.__chat.tag_config("error", foreground="#c01c28")

        row = ttk.Frame(right_panel)
        row.pack(fill=tk.X, pady=(6, 0))

        self.__user_text = ttk.Entry(row)
        self.__user_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.__user_text.bind("<Return>", lambda _e: self.__send())

        self.__send_button = ttk.Button(row, text="Envoyer", command=self.__send)
        self.__send_button.pack(side=tk.LEFT, padx=(6, 0))

        self.__user_text.focus()

    def __append_chat(self, text: str, tag: str) -> None:
        self.__chat.configure(state=tk.NORMAL)
        self.__chat.insert(tk.END, text, tag)
        self.__chat.configure(state=tk.DISABLED)
        self.__chat.see(tk.END)

    def __set_busy(self, busy: bool, status: str | None = None) -> None:
        self.__is_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for widget in (self.__send_button, self.__add_button, self.__delete_button):
            widget.configure(state=state)
        if status is not None:
            self.__status.set(status)

    # ------------------------------------------------------------------ #
    # Documents
    # ------------------------------------------------------------------ #

    def __refresh_documents(self) -> None:
        self.__listbox.delete(0, tk.END)
        self.__documents_ids = []
        for document_id, info in self.__knowledge.list_documents().items():
            self.__documents_ids.append(document_id)
            self.__listbox.insert(tk.END, f"{info['name']}  ({info['chunks']} chunks)")

    def __add_documents(self) -> None:
        if self.__is_busy:
            return

        paths = filedialog.askopenfilenames(
            title="Ajouter des documents",
            filetypes=[
                ("Documents", "*.pdf *.txt *.md"),
                ("PDF", "*.pdf"),
                ("Texte", "*.txt *.md"),
            ],
        )
        if not paths:
            return

        self.__set_busy(True, "Indexation en cours...")

        # Indexing calls Ollama and can take a while: run it in a thread so
        # the window stays responsive. The thread never touches the UI
        # directly; it only puts events in the queue.
        def worker() -> None:
            for path in paths:
                name = Path(path).name
                try:
                    self.__events.put(("status", f"Indexation de {name}..."))
                    _, count = self.__knowledge.add_file(Path(path))
                    self.__events.put(("status", f"{name} : {count} chunks indexés."))
                except Exception as error:
                    self.__events.put(("error", f"{name} : {error}"))
            self.__events.put(("indexed", None))

        threading.Thread(target=worker, daemon=True).start()

    def __delete_selected_documents(self) -> None:
        if self.__is_busy:
            return

        selection = self.__listbox.curselection()
        if not selection:
            messagebox.showinfo("Supprimer", "Sélectionne au moins un document.")
            return

        if not messagebox.askyesno(
            "Supprimer", f"Supprimer {len(selection)} document(s) de la base ?"
        ):
            return

        for index in selection:
            self.__knowledge.delete_document(self.__documents_ids[index])

        self.__refresh_documents()
        self.__status.set(f"{len(selection)} document(s) supprimé(s).")

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #

    def __send(self) -> None:
        if self.__is_busy:
            return

        question = self.__user_text.get().strip()
        if not question:
            return

        self.__user_text.delete(0, tk.END)
        self.__append_chat(f"Vous : {question}\n", "user")
        self.__append_chat("Assistant : ", "bot")
        self.__set_busy(True, "Réflexion en cours...")

        def worker() -> None:
            try:
                tokens, sources = self.__rag_engine.ask(question)
                for token in tokens:
                    self.__events.put(("token", token))
                self.__events.put(("sources", sources))
            except Exception as error:
                self.__events.put(("error", str(error)))
            finally:
                self.__events.put(("done", None))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Events coming from the worker threads (handled in the UI thread)
    # ------------------------------------------------------------------ #

    def __poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.__events.get_nowait()

                if kind == "token":
                    self.__append_chat(payload, "bot")
                elif kind == "sources":
                    if payload:
                        self.__append_chat(
                            "\nSources : " + ", ".join(payload) + "\n", "src"
                        )
                elif kind == "done":
                    self.__append_chat("\n", "bot")
                    self.__set_busy(False, "Prêt.")
                elif kind == "status":
                    self.__status.set(payload)
                elif kind == "indexed":
                    self.__refresh_documents()
                    self.__set_busy(False, "Indexation terminée.")
                elif kind == "error":
                    self.__append_chat(f"\nErreur : {payload}\n", "error")
                    self.__status.set("Erreur.")
        except queue.Empty:
            pass

        self.after(50, self.__poll_events)


def main() -> None:
    Application().mainloop()


if __name__ == "__main__":
    main()
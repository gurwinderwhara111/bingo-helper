    def _load_auto_daub_memory(self) -> None:
        if getattr(self, "_auto_daub_loaded", False):
            return
        self._auto_daub_loaded = True
        if self.card is None:
            return
        path = os.path.join(BASE_DIR, "temp", "auto_daub.json")
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("card") != (self.card if not isinstance(self.card, list)
                                 else self.card):
                # card mismatch -> ignore
                if d.get("card") != [list(r) for r in self.card]:
                    return
            self.auto_daub_clicked = set(tuple(x) for x in d.get("clicked", []))
            self.auto_daub_history = [tuple(x) for x in d.get("history", [])]
            if self.auto_daub_clicked:
                print(f"auto-daub: restored {len(self.auto_daub_clicked)} "
                      f"clicked cells from memory")
        except Exception as e:
            print("auto-daub memory load failed:", e)
PYEOF
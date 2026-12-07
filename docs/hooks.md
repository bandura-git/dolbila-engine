# Hooks

The engine is single-user out of the box: one owner from `.env`, plain files in `calls/`, nothing sent
anywhere. Everything a service would add goes through one class, `dolbila.hooks.Hooks`.

```python
from dolbila import hooks

class Mine(hooks.Hooks):
    def refuse_call(self, to, data_dir, meta):
        return super().refuse_call(to, data_dir, meta) or my_own_rule(to)

    async def call_ended(self, call, transcript, *, inbound, recorded):
        await my_queue.put(str(transcript))

hooks.use(Mine())
```

Or name it in the environment, so the worker loads it on start: `DOLBILA_HOOKS=mypackage.mymodule:Mine`.

| Method | When it runs | Default |
|---|---|---|
| `agent_name` | A call starts | `DOLBILA_AGENT_NAME`, else "Lisa" |
| `owner_for_number` | An inbound call arrives | The owner in `.env` |
| `is_own_number` | Before the owner's phone is rung | Your own caller IDs never ring |
| `refuse_call` | Before every dial | Blocklist, daily cap, do-not-call list |
| `call_dialed` | A call is about to be dialed | Counts it toward the daily cap |
| `records_audio` | A call starts | Only with `DOLBILA_RECORD=on`, never in rehearsals |
| `may_text_owner` | Before the patch-in text | Only with `DOLBILA_TEXT_OWNER=on` |
| `never_call_again`, `is_do_not_call` | They ask not to be called again | `calls/do-not-call.txt` |
| `mask`, `mask_rules` | Before anything is written to disk | ID numbers from the brief are masked |
| `store_call` | A call is written up | Markdown transcript plus a row in `INDEX.md` |
| `call_ended` | After the write-up | Nothing |

Rules for a hooks module:

- Call `super()` in `refuse_call` unless you mean to replace the safety checks. Loosening them is on you.
- An error in `call_ended` is logged and changes nothing: the transcript is already on disk. An error in
  any other hook stops that call, so keep them small.
- It runs inside the worker with the worker's keys. Load only code you trust.

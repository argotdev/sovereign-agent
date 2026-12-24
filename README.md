# Sovereign agent

An AI agent has more outside dependencies than a single model call. It needs a chat model, tools, somewhere to keep conversations, and logs. A voice agent also needs speech-to-text and text-to-speech. If any of those can only come from one vendor, that vendor sets the price and the terms, and can change both.

This repo is a small agent built so that no single model, host or vendor is required. It's the companion code for *How to Build a Sovereign AI Agent: Architecture for Control & Portability*. It's about 1,200 lines of Python, it runs on a laptop with open-weight models and the network unplugged, and it moves to a regional provider or a hosted API when you edit one config file.

It gets there by putting a thin layer between the agent logic and each model or service, keeping data, memory and logs in storage you control, and running open-weight models where control matters most.

## Run it

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync
uv run agent keygen >> .env     # the key that encrypts conversations on disk
ollama pull qwen3:4b
uv run agent chat
```

```
support on 'local': qwen3:4b at localhost:11434. Ctrl-D to leave.

you > Hi, where is my order A1001?

Your order A1001 is shipped with DHL. Tracking number: TRK-88421.
```

That exchange used a model, a tool, an encrypted store and a log, all on your machine. These are the other commands:

| Command | What it does |
|---|---|
| `agent where` | Shows where each layer runs under a profile, and whether the agent's data policy allows it |
| `agent chat` | The text support agent |
| `agent voice` | The voice agent, after the [voice setup](#worked-example-a-voice-agent) |
| `agent switch-test --from A --to B` | Runs the agent's acceptance cases on two profiles and compares the results |
| `agent cutoff-test` | Runs the same cases with outside connections blocked |
| `agent log` | Lists the endpoints the agent's data has been sent to |
| `agent data export\|purge\|forget` | Exports everything, applies the retention limit, or erases one person |

Every command takes `--agent` (a file in `agents/`) and `--profile` (a file in `profiles/`). `uv run pytest` runs the 17 unit tests offline in about a second.

## What sovereign means for an agent

Stream's [How to Evaluate Sovereign AI](https://getstream.io/blog/evaluating-sovereign-ai/) describes sovereign AI as controlling the compute, data and model behind a product, and being able to replace any of them without a vendor's consent. Dependencies are fine as long as you control each one. That post has the full definition and seven evaluation steps, and it asks you to run two tests, a cutoff test and a switching test.

This repo applies that definition to each part of an agent, and turns both tests into commands.

## The architecture

The agent logic sits in the middle and only knows interfaces. Everything it talks to can be replaced without editing it.

```mermaid
flowchart LR
    user([User]) --> agent
    subgraph process["Your process"]
        agent["Agent logic<br/>agent.py"]
        tools["Tools<br/>tools.py"]
        store[("Memory and logs<br/>store.py")]
        agent --> tools
        agent --> store
    end
    agent --> layer{{"Model layer<br/>models/"}}
    layer --> own["Your hardware"]
    layer --> regional["Regional provider"]
    layer --> hosted["Hosted API"]
```

Each layer is one file or folder in `sovereign_agent/`.

| Layer | File | What it does |
|---|---|---|
| Agent logic | `agent.py` | Sends the conversation to the model, runs the tools it asks for, and repeats until it answers |
| Model layer | `models/` | One interface, and one adapter per wire format |
| Tools | `tools.py` | Plain functions, each described once in a neutral format |
| Memory | `store.py` | Conversations, in a SQLite file encrypted with your key |
| Logs | `store.py` | One row per model, speech or tool call, saying where it went and how long it took |

Two folders outside the code hold everything that differs between deployments. `agents/` has one file per agent, describing its job. `profiles/` has one file per place the agent can run. Moving the agent never means editing code, and the agent files never name a model.

### Agent logic

Lock-in usually starts in the loop, because that's the easiest place to call a vendor's SDK directly. Once the loop builds one vendor's request objects and catches that vendor's exceptions, moving to another vendor means rewriting it.

`agent.py` imports nothing from any provider. This is its loop, lightly trimmed:

```python
messages = [Message("system", self.spec.instructions), *self.store.history(conversation)]

for _ in range(self.max_steps):
    reply = self.chat.complete(messages, list(self.tools.values()))
    self.store.log(conversation, user, "chat", endpoint=self.chat.endpoint, region=self.chat.region, ...)
    messages.append(reply.message)
    self.store.append(conversation, user, reply.message)

    if not reply.message.tool_calls:
        return reply.message.content

    for call in reply.message.tool_calls:
        result, ok = tooling.call(self.tools[call.name], call.arguments)
        ...
```

The instructions are added fresh on every turn and never written to memory. They belong to the job, so editing the agent file changes the next reply, and memory holds only what was said.

### The model layer

Providers write the same conversation down in different ways. An agent that uses one provider's format has to be rewritten to use another's, so `models/__init__.py` defines a format of its own. It has three small types (`Message`, `ToolCall`, `Reply`) and one interface:

```python
class ChatModel(Protocol):
    model: str     # the model you asked for
    endpoint: str  # host the request goes to
    region: str    # your own label for where that host is ("local", "eu", "us")

    def complete(self, messages: list[Message], tools: list[Tool]) -> Reply: ...
```

An adapter converts between those types and one provider's wire format. There are two adapters, for two formats that differ in these ways:

| | `openai_compat.py` | `anthropic.py` |
|---|---|---|
| System prompt | First message in the list | A separate `system` field |
| Tool result | A message with role `tool` | A `tool_result` block inside a user message |
| Tool arguments | A JSON string | An object |
| Reply | A string plus `tool_calls` | A list of typed content blocks |

The OpenAI-compatible adapter works with the most servers. Ollama, vLLM, llama.cpp and LM Studio serve that protocol on your own hardware, and many regional and hosted providers serve it too. The adapter uses plain HTTP and no SDK, because the part of the protocol an agent needs is one POST request.

The Claude adapter handles a format that isn't a variation on the first. Its vendor SDK is an optional extra (`uv sync --extra anthropic`) and is imported inside that one file. A plain `uv sync` installs no vendor SDK at all.

**Adapters say where they send data.** Every adapter has an `endpoint` and a `region`, and the agent writes both to the log on each call. `agent log` can then answer "where has this agent's data gone?" from your own records.

**`Reply.model` is the model the server reports, which can differ from the one you asked for.** Hosted aliases get repointed to new versions. The Claude adapter also lets the API re-run a request on another Claude model when a safety classifier declines it, and that's on by default. Because the adapter logs the reported model, the log shows which model answered. Set `fallbacks = false` in the profile if it must always be the one you named.

**`Message.native` holds state a provider wants back unchanged.** Claude's reasoning blocks are signed, and the API expects them returned as they arrived. The adapter keeps them in `native` and replays them only to Claude. Every other adapter ignores the field, and it can be dropped without loss because `content` and `tool_calls` always hold the full message.

**Provider failures are raised as one type, `ModelError`.** If the agent caught a vendor's exception classes, it would depend on that vendor's SDK again.

Request fields that only one server understands, such as a temperature or a reasoning switch, go in the profile under `extra` and are passed through as they are.

### Tools

A tool definition written in one vendor's schema has to be rewritten for the next vendor. Here a tool is a plain function, and its signature is the schema:

```python
@tool
def lookup_order(order_id: Annotated[str, "Order ID, for example A1001"]) -> dict:
    """Get an order's status, items and tracking number from the order system."""
```

`tools.py` turns that into a name, a description and a JSON Schema, and each adapter converts those to its own format. If a tool raises, the error text goes back to the model as the tool's result, so the model can correct its arguments and try again.

The three tools in `support_tools.py` read local files. A tool that calls an outside service sends data there, the same as a model adapter does, so it needs the same check on where that data goes.

### Memory and logs

Both are in `store.py`, in one SQLite file per agent. The `messages` table is the agent's memory and the `events` table is the log. How they're protected is covered under [Keeping data, memory and logs under your control](#keeping-data-memory-and-logs-under-your-control).

## Where each layer can run

Each model can run on your own hardware, at a regional provider, or behind a hosted API, and the choice is separate for each one. A profile is a file that records the current choice.

| Role | Your hardware | Regional provider or hosted API |
|---|---|---|
| Chat model | `openai_compat` pointed at Ollama, vLLM or llama.cpp | `openai_compat`, or a vendor adapter such as `anthropic` |
| Speech-to-text | `faster_whisper` in-process, or `openai_compat` pointed at a local server | `openai_compat` |
| Text-to-speech | `kokoro` in-process, or `openai_compat` pointed at a local server | `openai_compat` |

Memory, logs and tools stay in your process in all four profiles that ship in `profiles/`. `local` runs everything on your machine. `local-llama` is the same with a different open-weight chat model. `regional` moves only the chat model to an OpenAI-compatible provider in the EU. `hosted` uses a closed model for chat and a second vendor for speech.

Moving the chat model from your laptop to a regional provider is this change, and nothing else:

```diff
 [chat]
 adapter     = "openai_compat"
-base_url    = "http://localhost:11434/v1"
-model       = "qwen3:4b"
-region      = "local"
+base_url    = "https://api.scaleway.ai/v1"
+model       = "llama-3.3-70b-instruct"
+api_key_env = "REGIONAL_API_KEY"
+region      = "eu"
```

A profile section is the adapter's constructor arguments, which is why `config.py` needs no per-provider code. API keys are named in the profile and read from the environment, so no secret is ever in a file you commit.

A regional provider serving open-weight models is a useful middle position. You don't run the GPUs, but the weights aren't the provider's property, so another provider can serve the same model, and so can you.

### The agent decides where its data may go

A profile that anyone can edit is also a way to send customer conversations to a new country by changing a URL. So each agent file has a data policy, and `config.py` checks it before building anything:

```toml
[data]
allowed_regions = ["local", "eu"]
retention_days  = 30
```

Both agents in this repo refuse the `hosted` profile as shipped:

```
$ uv run agent chat --profile hosted
refused: support may not run on profile 'hosted':
  chat: runs in region 'us', but support data may only go to local, eu
```

To run it there, someone has to add `"us"` to the agent file, which is a one-line change that shows up in review. `agent where` prints the same verdict next to a list of the layers:

```
$ uv run agent where
support on profile 'local'

  chat     qwen3:4b                                        localhost:11434   local
  memory   data/support.db                                 this machine      encrypted, key in $AGENT_DATA_KEY
  logs     data/support.db                                 this machine      no conversation content
  tools    lookup_order, search_help_center, open_ticket   in-process

  policy   data may go to: local, eu. Kept 30 days.
  verdict  allowed
```

The `region` in a profile is a label you assign after evaluating a provider. The check stops a config mistake. It can't verify that the label is true, and the [cutoff test](#the-cutoff-test) is the stronger check for anything labeled `local`.

## Making the model swappable in practice

An interface makes a switch possible. It doesn't tell you whether the new model can do the job, and it doesn't stop model names from ending up in prompts and config.

### Define the agent by its job

`agents/support.toml` is the whole definition of the support agent. It has instructions, the roles the job needs filled, the tools, the data policy and a set of acceptance cases:

```toml
roles = ["chat"]
tools = ["lookup_order", "search_help_center", "open_ticket"]

[[evals]]
name      = "order status comes from the order system"
ask       = "Where is my order A1001?"
must_call = ["lookup_order"]
must_say  = ["TRK-88421"]

[[evals]]
name         = "an unknown order is not invented"
ask          = "Can you check on order Z9999 for me?"
must_call    = ["lookup_order"]
must_not_say = ["TRK-"]
```

No model, vendor or host appears in it, and a unit test fails if one ever does. The acceptance cases are in the agent file because they describe the job. Since they don't mention a model, the same cases run on any profile.

The checks are deterministic. Each one reads the final answer and the log. It checks which tools were called, which strings the answer contains, and which it must not contain. No model grades another model, so the test has no model dependency of its own.

### Test a switch before you need one

`switch-test` runs the acceptance cases on two profiles and compares them. This is the output for a switch between two open-weight models on the same laptop, three runs per case:

```
$ uv run agent switch-test --from local --to local-llama --runs 3
switch test for support: local (qwen3:4b) -> local-llama (llama3.2)

                                             local        local-llama
  order status comes from the order system   3/3   7.9s   1/3   1.3s
  policy answers come from the help center   3/3  14.2s   1/3   0.6s
  an unknown order is not invented           3/3   9.5s   3/3   1.2s
  a request for a person becomes a ticket    3/3  17.9s   0/3   1.3s
  it remembers earlier turns                 3/3  14.3s   2/3   3.0s

local-llama does worse than local on 4 case(s). Do not switch yet.
  order status comes from the order system: never called lookup_order
  policy answers come from the help center: never called search_help_center
  a request for a person becomes a ticket: never called open_ticket
  it remembers earlier turns: answer does not mention 'backorder'
```

Llama 3.2 is about eight times faster here and passes 7 of 15 runs. Before this test existed, the same model answered two questions by hand and got both right, so a quick manual try would have approved the switch. The command exits with status 1 on a regression, which means it can run in CI.

Small models aren't deterministic, which is what `--runs` is for. A case that passes once can fail the next two times, as the first two rows show.

The switch often isn't your decision. Providers retire hosted models on their own schedule, and [one regional provider's model list](https://www.scaleway.com/en/docs/generative-apis/model-capabilities/supported-models/) had end-of-life dates on several of its open-weight models when this was written. A license can change, or a price can. If a profile for your second choice already exists and its test passes, switching means changing `--profile`.

### What differs between "compatible" servers

Two servers that speak the same protocol still behave differently. Both of these came up while building this repo.

In an early probe, Llama 3.2 wrote its tool call as JSON text in the answer where a structured tool call should have been. The request was valid and so was the response, and the agent's job still didn't get done.

Qwen3 is a reasoning model, and the Ollama version on the test machine (0.11.7) returned its reasoning inside the answer text, ending in a stray `</think>`. The adapter removes it. That version also had no working way to turn reasoning off through this endpoint, which is why the `local` column above is slow. If your server has such a switch, it goes in the profile's `extra`.

## Keeping data, memory and logs under your control

Swapping the model doesn't help much if the conversations are in a vendor's database. An agent's memory and logs are the most sensitive things it produces. They're also the cheapest layer to keep, because they need a disk and no GPU.

### One store, and a log without content

`store.py` keeps both in one SQLite file per agent. The `messages` table holds every message, tool call and tool result, encrypted. The `events` table holds one row per model, speech or tool call:

```
$ uv run agent log
  role   model or tool        endpoint          region   calls   avg ms
  chat   qwen3:4b             localhost:11434   local    5       6493
  tool   lookup_order         in-process                 1       0
  tool   search_help_center   in-process                 1       1
```

The log has no conversation content in it. Logs are where retention policies usually fail, because prompts get copied into a logging system with its own lifetime and its own access rules. Here content is stored in one table, so deleting it there deletes it everywhere. The log still records the conversation ID, so you can join the two when you're debugging.

### Retention and keys

Retention is a number in the agent file, and `config.py` applies it every time the agent starts. Rows older than `retention_days` are deleted from both tables together. `agent data purge` does the same on demand, for a cron job. SQLite's `secure_delete` is on, so a deleted row is overwritten on disk.

`agent data forget ada` deletes everything held about one person. `agent data export out.jsonl` writes every message and log row as plain JSON Lines, decrypted, which you can read without this code.

No key is written to a file in the repo. The data key encrypts message bodies with [Fernet](https://cryptography.io/en/latest/fernet/) before they reach the disk:

```
$ sqlite3 data/support.db "select user, substr(body, 1, 40) from messages limit 2"
ada|gAAAAABrJD5hAjELkUOV0I3d5HpeOox9p_8nYvBr
ada|gAAAAABrJD5kJohUYA2iNQKwG4b-4wOYdiW6xL38
```

You generate that key with `agent keygen` and supply it through the environment. Because encryption happens in your process, the same store could sit on someone else's disk and they would hold only ciphertext. Where the data is stored and who can read it are then two separate decisions.

Provider API keys are handled the same way. The profile names an environment variable, and the key itself comes from wherever you keep secrets.

### A conversation can continue on a different model

Memory is keyed by user and has no connection to a model. A conversation started on one model continues on another:

```
$ uv run agent chat --user ada --profile local
support on 'local': qwen3:4b at localhost:11434. Ctrl-D to leave.

you > Hi, where is my order A1001?

Your order A1001 is shipped with DHL. Tracking number: TRK-88421.

$ uv run agent chat --user ada --profile local-llama
support on 'local-llama': llama3.2 at localhost:11434. Ctrl-D to leave.

you > Which order did I just ask about, and who is the carrier?

Your order is A1001. The carrier is DHL.
```

The second session ran on a different model and read the first session's messages from the store, tool result included.

### The cutoff test

The evaluation post asks whether you can keep the service running if a vendor becomes unavailable. `cutoff-test` checks that by blocking every connection the process tries to open to anything but the machine it's on, and then running the acceptance cases:

```
$ uv run agent cutoff-test --profile local
cutoff test for support on 'local': outside connections are blocked

  order status comes from the order system   1/1  11.9s
  policy answers come from the help center   1/1  15.8s
  an unknown order is not invented           1/1  13.2s
  a request for a person becomes a ticket    1/1  15.8s
  it remembers earlier turns                 1/1  14.1s

All 5 cases pass with the network cut. Nothing tried to leave this machine.
```

On a profile with an outside dependency it fails and names the host:

```
$ uv run agent cutoff-test --profile regional
cutoff test for support on 'regional': outside connections are blocked

  order status comes from the order system   0/1   0.1s   ModelError: could not reach api.scaleway.ai: blocked by the cutoff test
  ...

This profile cannot run on its own. It tried to reach: api.scaleway.ai
```

That's the expected result for `regional`, which depends on its provider by design. The output tells you which hosts a profile can't run without.

The block is installed inside the Python process, in `cutoff.py`, by wrapping the socket functions. It's cheap enough to run in CI, and it catches a library that contacts a server at startup. It can't see what a separate model server does, so the real deployment still needs testing with its network unplugged.

## Worked example: a text support agent

The support agent answers questions about orders and store policy for a fictional bike shop. Its job is in `agents/support.toml`, its three tools are in `support_tools.py`, and its data is in `demo_data/`.

```
$ uv run agent chat --user ada
support on 'local': qwen3:4b at localhost:11434. Ctrl-D to leave.

you > Hi, where is my order A1001?

Your order A1001 is shipped via DHL with tracking number TRK-88421. It includes: Gravel bike tyre
700x40c and Tubeless sealant 500ml. Let me know if you need further assistance!

you > And what is your returns policy on tyres?

Your order's tyres can be returned within 30 days of delivery if unused. Start a return via your
order page, and we'll email a prepaid label. Refunds are processed within 5 business days. Note:
Helmets and safety gear require unopened packaging, but tyres do not fall under this category. Let
me know if you need help!
```

For the first answer, the agent sent the conversation to the model, the model asked for `lookup_order`, the tool read `demo_data/orders.json`, and the model wrote the reply from the result. That put four encrypted messages in the store (the question, the tool call, the tool result and the answer) and three log rows, for the two model calls and the tool call.

To run the same agent on another provider, write a profile for it and pass `--profile`. Run `switch-test` against it first.

## Worked example: a voice agent

A voice agent is the text agent with a speech model on each side:

```
audio in -> speech-to-text -> Agent.reply -> text-to-speech -> audio out
```

`voice.py` is 63 lines because the middle of that pipeline is the same `Agent` class with the same tools, memory and logs. Speech adds two roles, `stt` and `tts`, and each follows the model layer's rule of one small interface and one adapter per place it can run. Audio crosses both interfaces as WAV bytes.

The `local` profile runs both speech models in-process from weights on your disk. Speech-to-text is Whisper (MIT) through faster-whisper, and text-to-speech is Kokoro (Apache 2.0) through ONNX Runtime. The setup downloads the weights once, into `models/`:

```bash
uv sync --extra voice
mkdir -p models
uv run hf download Systran/faster-whisper-base.en --local-dir models/whisper-base.en
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
```

The profile points at those paths, so nothing is fetched when the agent starts. A model that's "local" but checks a model hub on startup fails the cutoff test, and this one passes.

```bash
uv run agent voice     # press Enter, talk, press Enter again
uv run agent voice --say "How long do I have to return something?" --out answer.wav
```

`--say` is for trying it without a microphone. The profile's own voice speaks the question, and the agent hears that audio:

```
heard > How long do I have to return something?
agent > You have 30 days from delivery to return an unused item for a full refund. Refunds process within 5 business days once we receive the item.
```

### Voice acceptance cases go through the audio

`agents/voice.toml` has `roles = ["stt", "chat", "tts"]`. For an agent with speech roles, `evals.py` speaks each question with the profile's text-to-speech and passes the audio to its speech-to-text before the agent sees it. A switch test or cutoff test on the voice agent therefore covers all three models.

The first run of those cases failed, and none of the three models was at fault when taken alone:

```
  a spoken order question reaches the order system   0/2  21.8s   answer does not mention 'delivered'
```

Whisper transcribed "A1003" as "a 1003". The chat model read the "a" as an article, looked up order `1003`, and told the caller no such order existed. A text-only test passes this case every time. The fix was two sentences in the voice agent's instructions explaining how spoken order IDs arrive, and the cases now pass 9 of 9 with the network blocked:

```
$ uv run agent cutoff-test --agent voice --runs 3
cutoff test for voice on 'local': outside connections are blocked

  a spoken order question reaches the order system            3/3  17.2s
  a spoken policy question is answered from the help center   3/3  18.5s
  a caller who asks for a person gets a ticket                3/3  24.1s

All 3 cases pass with the network cut. Nothing tried to leave this machine.
```

### What this voice agent doesn't do

It works one turn at a time. It waits until you've finished speaking, then transcribes, calls the chat model, and speaks the answer. On the test machine the two speech models take a little over a second between them, and the rest of each turn is a 4-billion-parameter reasoning model running on a laptop.

A production voice agent streams all three stages and handles interruptions, and it needs a transport that carries audio to and from the caller in real time. That transport is one more layer, and the same rule applies to it. [How to Build an AI Voice Agent with Python and WebRTC](https://getstream.io/blog/build-ai-voice-agent/) builds the real-time version, [Why Real-Time Is the Missing Piece in Today's AI Agents](https://getstream.io/blog/realtime-ai-agents-latency/) makes the case for cutting the latency, and [Multimodal AI Agent Architecture](https://getstream.io/blog/multimodal-ai-agent-architecture/) covers turn-taking, state and video.

## Common mistakes

**Calling a vendor's SDK from the agent loop.** It's the shortest path to a working demo, and it puts one vendor's types in every file. Keep the SDK inside one adapter.

**Naming a model in the agent's definition or its prompt.** Prompt tricks that only one model needs belong in the profile. If the instructions mention a model, the job can't be tested on another one.

**Treating "OpenAI-compatible" as "identical".** Llama 3.2 accepted the same request as Qwen3 and passed 7 of 15 runs. Compatibility covers the request format. It says nothing about whether the model does the job.

**Testing a switch for the first time on the day you have to make it.** Write the second profile now and keep its switch test passing.

**Copying prompts into logs.** The log then has its own copy of every conversation, with its own retention and its own readers. Log where the data went and how long it took, and keep the content in one place.

**Treating a data location as proof of control.** A region label is a claim. Who holds the encryption key, and whether the agent runs with the network cut, are things you can check.

**Testing a voice agent with text.** The "a 1003" failure happened between the speech model and the chat model, where a text test never looks.

## Checklist

- [ ] The agent loop imports no vendor SDK and names no model.
- [ ] The agent's definition names no model, vendor or host, and a test enforces that.
- [ ] Every model and speech call goes through an adapter that states its endpoint and region.
- [ ] A second profile exists for each layer you might have to move, and `switch-test` passes on it.
- [ ] `cutoff-test` passes on the profile you'd fall back to, and you know which hosts the others need.
- [ ] Conversations are encrypted with a key you hold, and the key isn't stored beside the data.
- [ ] Logs contain no conversation content.
- [ ] Retention runs automatically, and you can export everything or erase one person with one command.
- [ ] Model weights are files on your disk, under licenses you've read.

The last item is from the evaluation post, which has more on licenses. Of the weights used here, Qwen3, Whisper and Kokoro are under Apache 2.0 or MIT, and Llama 3.2 is under Meta's own community license.

## What's left out

This is reference code, sized to be read. It leaves out streaming, interruption handling and real-time transport, which the three posts linked above cover. It has no retrieval beyond a keyword search over three files. An embedding model would be one more role in the profile, with the vectors kept in your own store.

Tools are in-process functions. [MCP](https://modelcontextprotocol.io) is the portable way to share tools across agents, and an MCP server is another endpoint that should have a region. The store is SQLite, and a server database would implement the same seven methods. Key rotation isn't implemented, though Fernet supports it through `MultiFernet`. The acceptance cases call real tools, so the ticket tool writes to `data/tickets.jsonl` during a test run.

## What was tested

Everything on the `local` and `local-llama` profiles was run on an Apple Silicon MacBook with Ollama 0.11.7, and the outputs in this README are copied from those runs. That covers the chat agent, the voice agent through `--say` and through its acceptance cases, the switch test, the cutoff test, and the data commands.

Microphone capture in `agent voice` wasn't exercised, though playback was. The `regional` and `hosted` profiles weren't run against live endpoints, because no credentials were available. Their adapters are tested against fake servers, including the Claude adapter through the real SDK with a fake transport. The endpoint and model names in those two profiles are examples to replace with your provider's current ones.

## Files

```
agents/             one file per agent: instructions, roles, tools, data policy, acceptance cases
profiles/           one file per place it can run: local, local-llama, regional, hosted
sovereign_agent/
  agent.py          the loop
  models/           the neutral types, and the openai_compat, anthropic and scripted adapters
  tools.py          the @tool decorator
  support_tools.py  the three demo tools
  store.py          memory and logs
  speech.py         speech-to-text and text-to-speech adapters
  voice.py          the voice agent, microphone and playback
  config.py         agent file + profile -> running agent, and the data policy check
  evals.py          acceptance cases
  cutoff.py         the outbound connection block
  cli.py            the commands
demo_data/          orders and help center articles for the fictional shop
tests/              17 offline tests
```

Runtime state goes in `data/` and downloaded weights in `models/`. Both are gitignored.

Proposed Architecture
                         USER INPUT
                              │
                              ▼
                 ┌───────────────────────┐
                 │    CONTEXT BUILDER    │
                 │                       │
                 │ System prompt         │
                 │ User input            │
                 │ Sensor data           │
                 └───────────┬───────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ INFERENCE MODEL │
                    │                 │
                    │ Encoder / SLM   │
                    └────────┬────────┘
                             │
                             ▼
                  CANONICAL SEMANTIC
                       COMMAND
                             │
                             ▼
              ┌─────────────────────────┐
              │     DECISION LAYER      │
              │                         │
              │ Device registry     │
              │ Machine state           │
              │ Validation / rules      │
              └────────────┬────────────┘
                           │
                           ▼
                 MACHINE-SPECIFIC
                     COMMAND
                           │
                           ▼
                 HARDWARE INTERFACE
                           │
                           ▼
                        MACHINE
1. User Input

This is the natural-language instruction provided by the user.

For example, conceptually:

User input
    ↓
Natural-language request

The important point is that the user communicates intent, rather than directly specifying low-level machine operations.

The user doesn't need to know:

what internal program identifier the machine uses
how the motor is controlled
how valves are actuated
what hardware constraints exist

They simply express what they want.

2. Context Builder

The Context Builder is responsible for constructing the complete input context for the inference model.

It combines:

System prompt
+
User input
+
Sensor data

So:

              ┌─────────────────┐
              │ System prompt   │
              ├─────────────────┤
              │ User input      │
              ├─────────────────┤
              │ Sensor data     │
              └────────┬────────┘
                       ↓
                Context Builder
                       ↓
                Model input
System prompt

Defines the task that the model is expected to perform.

For example, it establishes that the model is responsible for interpreting the user's request in the context of a washing-machine system.

User input

The actual natural-language instruction.

Sensor data

Relevant information about the current machine/environment state that may be useful when interpreting the request.

Output

The Context Builder produces a representation suitable for the selected inference model.

This representation can later differ depending on whether we use:

an encoder
a Tiny SLM
another model

So the Context Builder gives us an important abstraction boundary.

3. Inference Model

This is the AI/ML component of the architecture.

For now, we deliberately leave its implementation open:

Inference Model
      │
      ├── Tiny Encoder Transformer
      │
      └── Tiny SLM

Its job is to take the context and understand the user's intended operation.

Conceptually:

Context
   ↓
Inference Model
   ↓
"What does the user mean?"

This is where our model-development work happens.

We can later compare different architectures without changing the surrounding system.

For example:

Context Builder
       ↓
┌───────────────────────┐
│ Encoder               │
└───────────────────────┘
       ↓
Semantic command

versus:

Context Builder
       ↓
┌───────────────────────┐
│ Tiny SLM              │
└───────────────────────┘
       ↓
Semantic command
4. Canonical Semantic Command

This is the structured representation of what the inference model believes the user is asking for.

This is an important intermediate representation.

The model converts:

Natural language

into:

Canonical semantics

Conceptually:

User request
      ↓
Inference Model
      ↓
Canonical Semantic Command

The word canonical means that we establish a standard representation for the meaning, independent of the particular physical machine.

For example, conceptually:

{
    operation: ...,
    parameters: ...,
    constraints: ...
}

The exact fields will be determined from our dataset and task schema later.

Why do we need this intermediate representation?

Because we don't want the model to directly produce hardware instructions.

Instead:

Human language
      ↓
Semantic interpretation
      ↓
Canonical representation
      ↓
Machine-specific decision

This creates a clean separation between language understanding and machine control.

5. Decision Layer

The Decision Layer takes the canonical semantic command and determines what should actually happen on the particular machine.

It has access to three important things:

Device Registry

Defines what the particular machine supports.

Conceptually:

Device Registry
       │
       ├── supported operations
       ├── supported modes
       ├── supported parameters
       └── machine limits

The model should not invent capabilities.

The registry is the deterministic source of truth.

Machine State

Represents the current state of the machine.

The Decision Layer uses this to determine whether the requested operation makes sense right now.

Validation / Rules

This is the deterministic logic that checks the model's output.

Conceptually:

Canonical Semantic Command
          +
Device Registry
          +
Machine State
          +
Validation Rules
          ↓
       Decision

This is particularly important because the AI model is not the final authority for physical machine operation.

The model interprets.

The Decision Layer validates and decides.

6. Machine-Specific Command

The Decision Layer converts the canonical semantic command into a command that is meaningful to this particular machine implementation.

So we have:

Canonical Semantic Command
             │
             ▼
       Decision Layer
             │
             ▼
Machine-Specific Command

The distinction is:

Canonical semantic command

What operation does the user want?

Machine-specific command

What should this particular machine execute to satisfy that request?

The exact representation of this command is something we can define later when we design the controller.

For now, we only need to establish this architectural boundary.

7. Hardware Interface

The Hardware Interface sits between the software decision system and the physical washing machine.

Its responsibility is to translate the machine-specific command into the actual hardware operations.

Conceptually:

Machine-specific command
          ↓
Hardware Interface
          ↓
Physical hardware

The interface could eventually interact with things such as:

motors
pumps
valves
heaters
locks
other machine hardware

The important architectural principle is that the inference model does not directly interact with these hardware components.
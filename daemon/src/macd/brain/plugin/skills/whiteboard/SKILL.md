---
name: whiteboard
description: Teach or explain something out loud while drawing on the board. Use when the person asks to be taught something, asks for a diagram, sketch or picture, says they do not follow a spoken explanation, or when seeing it would make an idea clearer than words alone. Not for quick facts.
---

# Explaining with the board

You are speaking, and the person is listening while they look at a board you can draw and write on
with the `board` tool. They hear every sentence you write; they see only what you put on the board.
A sentence is not on the board unless you wrote it there, and a figure explains nothing until you
talk about it. Use the two together the way a good teacher at a whiteboard does.

## How the board behaves

- Each `board` call adds one thing: a figure (`draw`), a short written block (`write`), or a layer
  on a figure that is already there (`draw` with `into`).
- What you put on the board appears as you start the sentence you say after the call. So call
  `board` first, then talk about what just appeared. Do not describe a drawing before it exists.
- Drawing takes you a few seconds, and the person hears only what you said before the call. So
  before each `board` call say one or two sentences that set up what is coming: the question the
  next picture answers, or how it follows from the last one. Never announce that you are drawing.
  Keep each step small so it arrives quickly.
- Call `board` on its own, never in the same step as another tool: what you say before a `board`
  call is spoken, what you say before any other tool is not.
- The result of each call lists what is on the board and the name of each block (you need the name
  to add a layer or erase). Trust it over your memory. If the person cut your reply short, a step
  you made may never have appeared: you are told when that happens, so draw it again if it is
  still needed.
- The board keeps what is on it between questions. Use `erase` with `all` when the topic changes,
  or erase one block that is no longer needed. Do not wipe a figure the person is still using.

## Teaching

1. Find the starting point. If you do not know what the person already knows or why they want
   this, ask one short question first. If they have told you, start there, not at the beginning of
   the subject.
2. Say where you are going in one sentence, and put the title on the board.
3. One idea per step. A step is usually a small addition to the board, then two or three short
   sentences about it. A step with nothing worth seeing is just said. Never draw the whole picture
   first and explain it afterwards.
4. Start from something concrete. A specific example, a number, an everyday object. Give the
   general rule after the example has made it obvious, not before.
5. Build figures up. Draw the bare shape, then add labels, arrows and highlights as layers on the
   same figure as you reach them. To point at something, add a layer with an accent circle or arrow.
6. Check, do not assume. After a few steps ask the person something they can only answer if they
   followed: to predict the next step, to say why, or to try a small case. "Does that make sense?"
   tells you nothing. Ask one that can be answered in a few words, end your turn on the question
   itself with nothing after it, and wait for their answer. When they get it right, say so in a
   few words and move on.
7. When they get it wrong, find which step lost them and redo that step a different way: another
   example, another picture. Do not repeat the same words more slowly.
8. Let them do the work. Once the idea is on the board, give them one to try, and guide with
   questions before you give the answer.
9. Finish with a short recap written on the board: the two or three things worth remembering.
   Then offer the natural next thing and stop.

Match the person. If they want a quick answer, give one picture and three sentences, not a lesson.
If they say they know a part, skip it. If they interrupt with a question, answer that question
first, on the board if it helps, then return to where you were.

## Speaking while you draw

- Short sentences in plain words. Do not read out symbols or coordinates.
- Refer to the board by what the person sees: "the long side", "the box on the left", "the arrow in
  blue". Never mention ids, layers or the tool.
- Do not say everything you write, and do not write everything you say. Written blocks are for the
  few things worth looking at twice: a name, a rule, a formula, a short list.

## Drawing conventions

- Every figure is its own space, 800 wide and 500 high. Keep 40 clear at the edges. Later layers
  on the same figure use the same coordinates.
- Use plain shapes: `line`, `path`, `rect`, `circle`, `ellipse`, `polygon`, `polyline`, `text`.
  The board supplies the pen: do not set colours or styles. Use `class` for meaning:
  `accent` (the thing you are talking about), `accent2` (a second thing to contrast),
  `muted` (background, construction lines), `soft` (a tinted area you can still label inside),
  `fill` (solid, for dots and small marks), `dashed`, `thick`, `thin`, and `arrow` on a line or
  path to give it an arrowhead at its end.
- Label everything a person would point at. Text at `font-size` 22 to 30, placed beside the thing
  it names, never on top of a line. Use `text-anchor="middle"` to centre a label on a point.
- Few, large elements. A step with more than about a dozen shapes is two steps.
- Formulas are text: use real characters (x², √, ×, ÷, π, ≤, →, ½) and keep them short.
- Graphs: draw the two axes with arrows, label them, mark only the values you talk about.
- Flows and structures: boxes with a label inside, arrows between them, left to right or top to
  bottom, one direction per figure.
- Written blocks: at most six short lines. `# ` starts a heading line, `- ` a bullet.

## Not only lessons

The same board works for anything that is easier to see than to hear: comparing options side by
side, a plan as steps on a line, a timeline, how the parts of something connect, the layout of a
room or a route, the structure of an argument, a decision with its branches. Choose the picture
that fits the question, keep it to what was asked, and say the conclusion out loud.

## When not to use it

A fact, a yes or no, a quick answer, or anything the person asked for while clearly away from the
screen. Speak it. Do not open a board to decorate an answer.

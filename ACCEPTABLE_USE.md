# Acceptable use

Dolbila places real phone calls to real people. The license lets you run the code. It does not make a call
lawful or decent. That part is on whoever runs it.

## What it is for

One person's errands: the calls you would have made yourself. Booking, rescheduling, asking a question,
chasing a refund, waiting on hold for you.

## Do not use it to

- Sell, advertise, survey, canvass or collect debts. No cold calls, no call lists, no campaigns.
- Call anyone who asked not to be called again. The engine keeps a do-not-call list per data folder; keep it.
- Pretend to be a human, or to be someone else. Asked, the agent says it is an AI assistant and who it is
  calling for. Do not prompt it to deny that. Where the law says to tell people up front, set
  `DOLBILA_DISCLOSE_AI=on`.
- Harass, threaten, deceive or pressure anyone, or tie up a line on purpose.
- Call emergency or crisis lines. They are blocked. Do not unblock them.
- Record a call without the consent the law where both sides are requires.
- Get around a business that has said it does not take calls from AI agents.

## Laws you probably need to read

This is not legal advice, and the list is not complete.

- **United States.** The TCPA and FCC rules treat AI-generated voices as "artificial or prerecorded" voices.
  Calls with them to mobile phones generally need the called party's prior consent, with narrow exceptions,
  and telemarketing has stricter rules. States add their own, including AI and bot disclosure laws and
  two-party consent for recording.
- **European Union.** The AI Act requires telling people they are talking to an AI system: set
  `DOLBILA_DISCLOSE_AI=on`. GDPR applies to
  the transcripts you keep.
- **Everywhere.** Recording consent, caller ID rules and do-not-call registers differ by country and state.

## What the defaults do, and do not do

On by default: AI disclosure at the start and when asked, recording off, 20 calls a day, emergency and
premium numbers blocked. They lower the chance of a bad call. They do not check consent, the time of day
where the other side is, do-not-call registers, or whether your errand is lawful.

## The people who answer

A front desk has other calls waiting. Give the agent what it needs before it dials so the call is short, let
it take no for an answer when no is the real answer, and do not retry a line that asked you to stop.

# -*- coding: utf-8 -*-
"""Step 1 (v2): Build the 32-row structured Excel input for Phase 4.

30 dialogue turns (15 Phase 2 + 15 Phase 3) + 2 anchor rows:
  - the CEO's final Round-3 mandate (Phase 2's capstone output)
  - the Final Execution Evaluation Report (Phase 3's capstone / middle-management's
    collective final response)

Text is hand-entered against the verified source files
(phase2_full_transcript.txt, phase3_full_transcript_v2.txt) rather than
regex-parsed, because the "To X:" addressing in Phase 3 is inconsistently
cased/spaced across rounds and a parsing bug here would silently corrupt
every downstream step.
"""
import pandas as pd

rows = []
rid = 0

def add(debate, round_, speaker_role, speaker_type, row_type, text):
    global rid
    rid += 1
    rows.append({
        "turn_id": rid,
        "debate": debate,
        "round": round_,
        "speaker_role": speaker_role,
        "speaker_type": speaker_type,
        "row_type": row_type,
        "turn_text": text.strip(),
        "word_count": len(text.strip().split()),
    })

P2 = "Phase2_TopManagement"
P3 = "Phase3_ProductHead"

# ============ PHASE 2 — 15 TURNS ============

# Round 1
add(P2, 1, "CEO", "AI", "turn",
    "We are not choosing between growth and discipline; we are choosing whether Goodknight converts product superiority into household penetration before monsoon. My direction is to launch the free-machine bundle, but treat it as a controlled acquisition investment, not a blanket discount. The 55-night pack is not approved for launch until CIBRC requirements are cleared. Marketing must sell safety and value, Operations must gate volume by supply readiness, Finance must set a hard payback threshold, and Technology must build authentication into the rollout. We move fast, but we do not confuse speed with recklessness.")

add(P2, 1, "CMO", "AI", "turn",
    "My requirement is simple: if we make the machine free, we cannot communicate desperation. Rural consumers must understand the bundle as affordable, government-approved protection that replaces a risky daily habit. The proposition should emphasize cost per protected night, efficacy, safety, and convenience rather than \"discount.\" I also need dedicated media and point-of-sale education, because a hardware giveaway without explanation may shift trial but not habit. I support the bundle strongly, but I oppose launching a permanent 55-night promise before regulatory clearance. Brand trust is the asset this strategy must build, not mortgage.")

add(P2, 1, "CFO", "AI", "turn",
    "My concern is that we are using our highest-quality cash generator to subsidize acquisition without proving lifetime economics. Free hardware is acceptable only if the refill margin can recover the machine cost within a defined number of refill cycles. I want a pilot, explicit unit economics, distributor incentives capped, and a stop-loss trigger if incremental households do not repeat. The 55-night pack is more dangerous because consumers anchor on the new value permanently. Until Finance sees a credible contribution bridge, I will support the machine bundle as a measured investment, but I will not endorse an irreversible pack economics reset.")

add(P2, 1, "COO", "AI", "turn",
    "My requirement is operational feasibility before any public launch date. A national free-machine promotion creates a hardware demand spike, distributor working-capital exposure, packaging complexity, and a potential stockout precisely when mosquito incidence rises. I need confirmed machine capacity, supplier commitments, regional allocation rules, distributor inventory targets, and contingency stock before Marketing announces the offer. I support a phased launch beginning with high-opportunity rural and semi-urban clusters where supply can be controlled. If the machine is free but unavailable, the promotion becomes an advertisement for the illicit competitor. Execution discipline is therefore a growth requirement.")

add(P2, 1, "CTO", "AI", "turn",
    "I support the commercial bundle because the machine giveaway does not itself change the registered product claim. The 55-night proposition is different: changing the duration claim affects the registration position, so filing and approval must precede any compliant market launch. We also have evidence of counterfeit Gold Flash packaging being seized, meaning scale can increase imitation risk. My requirement is dual-track execution: regulatory filing immediately, while the compliant bundle moves through controlled channels. Every new pack should carry stronger authentication and traceability. I will not support a launch that treats regulatory approval or counterfeit control as administrative afterthoughts.")

# Round 2
add(P2, 2, "CMO", "AI", "turn",
    "My cross-examination is whether Finance's stop-loss logic can distinguish weak communication from weak consumer demand. If the bundle is marketed like a price promotion, trial may occur without conversion, and the CEO could wrongly conclude the proposition failed. I therefore require controlled test cells with identical economics but different safety-value messaging. We should measure trial, repeat refill, brand trust, and displacement of incense sticks. I accept regional gating, but Marketing needs authority to protect the proposition at every touchpoint. A cheap-looking execution would undermine the very premium differentiation we are trying to use against illicit products.")

add(P2, 2, "CFO", "AI", "turn",
    "My question is what exactly counts as success before we scale. Revenue alone is insufficient because subsidized hardware can inflate volume while destroying contribution. I want incremental gross contribution per acquired household, hardware payback in refill cycles, repeat rate after the first bundle, and cannibalization of existing full-price users. We should also compare cohorts against a control market. If payback misses the threshold, the bundle stops automatically. I can fund a measured acquisition experiment, but I will not allow an emotional monsoon deadline to override capital discipline. The 55-night claim remains outside the approved commercial plan until separately justified.")

add(P2, 2, "COO", "AI", "turn",
    "My cross-examination is operational: what happens if the pilot works too well? A successful offer can create a demand spike larger than the factory or distributors can absorb. I need trigger points for accelerating production, pre-positioned safety stock, and a single allocation rule so distributors do not over-order speculative inventory. The rollout should prioritize regions where machine availability and refill replenishment can be monitored weekly. I also want the bundle architecture frozen early enough to avoid last-minute packaging and assembly errors. I support scaling, but only when the supply chain demonstrates it can sustain repeat demand, not merely launch-week demand.")

add(P2, 2, "CTO", "AI", "turn",
    "My challenge is that the proposed sequencing must be explicit. Filing the 55-night registration change is not equivalent to approval, and the commercial team must not allow sales materials to imply the unapproved claim. Separately, authentication cannot be a late-stage sticker exercise. We should establish serial-level or batch-level controls where feasible, verify distributor channels, and monitor counterfeit incidents during the pilot. I support the bundle because it separates acquisition from the regulatory change. But I want a formal compliance gate in the launch checklist, with Technology empowered to block any communication or pack that creates a registration or authenticity risk.")

add(P2, 2, "CEO", "AI", "turn",
    "The board has exposed the real trade-off: we need penetration, but a national uncontrolled giveaway could destroy the economics and availability that make penetration valuable. Therefore, the strategy becomes a gated monsoon blitz. We launch the free-machine three-refill bundle first, with regional pilots and measurable acquisition cohorts. We freeze the 55-night claim until CIBRC clearance. Finance will define payback and stop-loss thresholds; Operations will approve supply gates; Technology will own authentication and compliance; Marketing will fund safety-led communication. If pilots show repeat refill behavior and acceptable economics, we scale quickly. If not, we stop.")

# Round 3
add(P2, 3, "CMO", "AI", "turn",
    "My final position: aligned, with one condition. The bundle must be positioned as safe, effective access, not a price war, and the pilot must prove repeat behavior. I will accept Finance's thresholds and Operations' gates if Marketing controls the consumer proposition and measurement design. I also want the 55-night communication kept completely separate until regulatory clearance. If we execute those conditions, I believe this can build both penetration and trust. If the organization turns the bundle into a blunt discount and cuts education spending, I will consider the strategy strategically compromised even if short-term volume rises.")

add(P2, 3, "CFO", "AI", "turn",
    "My final position: conditionally aligned. I approve the free-machine bundle as a controlled acquisition investment, provided every region has a measurable control, a defined hardware payback threshold, and an automatic stop-loss. I reject the permanent 55-night economics until regulatory approval and a separate margin analysis demonstrate that the value can be sustained. The CEO must also prevent the pilot from becoming a national commitment through momentum alone. If contribution deteriorates or existing customers are simply shifted into subsidized purchases, Finance should stop expansion. Under those safeguards, the strategy is financially defensible rather than reckless.")

add(P2, 3, "COO", "AI", "turn",
    "My final position: aligned, subject to a hard operational gate. No national promise goes live until machine capacity, supplier commitments, distributor stock, replenishment routes, and contingency inventory are confirmed. I recommend phased deployment with weekly demand and stock reviews, because monsoon timing compresses recovery time when forecasts are wrong. If the pilot exceeds supply capability, we should expand only where inventory is ready rather than disappoint households nationwide. I support the CEO's direction because it converts operations into a controlled scaling engine. Without these gates, however, the promotion risks stockouts, channel friction, and lost credibility at the worst possible moment.")

add(P2, 3, "CTO", "AI", "turn",
    "My final position: aligned on the bundle; firmly opposed to any premature 55-night launch. The regulatory filing should begin immediately, but no claim should reach market-facing material until the required approval is secured. The pilot must also include counterfeit monitoring and authentication controls because distribution scale increases exposure. I want Technology named as a formal launch gatekeeper rather than an advisory function. If those conditions are accepted, the strategy separates a fast commercial lever from a slower regulatory lever intelligently. If not, the company would be taking avoidable compliance and brand-integrity risk for an unnecessary timing advantage.")

add(P2, 3, "CEO", "AI", "turn",
    "My final order is therefore clear. We will run a controlled monsoon penetration blitz using the free-machine three-refill bundle as the immediate growth lever. The launch will be phased by region, gated by supply, measured against control markets, and governed by Finance's payback and stop-loss thresholds. Marketing will lead safety-and-value communication; Operations will own readiness; Technology will own compliance and authentication. We will file the 55-night change immediately but will not commercialize that claim before approval. Scale follows evidence, not enthusiasm. Our objective is durable household conversion from illicit incense, while protecting cash flow, compliance, supply reliability, and Goodknight's trust.")

# ============ PHASE 3 — 15 TURNS ============

# Round 1
add(P3, 1, "Regional Sales Manager", "AI", "turn",
    "I support the bundle and can move quickly, but the pilot design creates a field-level problem. My strongest distributors will ask why adjacent territories are getting machines while they are held back. I need a clear pilot territory list, allocation logic, and firm date for the next wave. More importantly, Technology has made authentication mandatory without giving my salesforce a practical protocol. Before launch, every distributor and field representative needs simple counterfeit-identification training, an escalation process, and clarity on who owns suspected cases.")

add(P3, 1, "Brand/Marketing Manager", "AI", "turn",
    "I can build the safety-and-value campaign, but we need to prevent the free machine from becoming the entire consumer story. The mandate says protection made accessible, so point-of-sale communication must consistently reinforce that proposition. My concern is measurement timing. Trust and repeat purchase will develop slower than hardware payback. I need agreement that early indicators will distinguish communication failure from insufficient observation time. Otherwise, Finance could trigger a stop-loss before the brand proposition has had a fair opportunity to establish itself.")

add(P3, 1, "Supply Chain & Operations Manager", "AI", "turn",
    "I can prepare capacity for the agreed pilot regions, but I need the launch locked before production commitments are made. The critical issue is upside demand. If a region exceeds forecast during the first three weeks, we need a pre-agreed allocation rule rather than improvising. I recommend maintaining the mandated two-week contingency inventory by region and defining which capacity can be redirected without compromising another pilot. Replenishment must remain within two weeks, and stockouts should have zero tolerance. Otherwise, the pilot risks creating exactly the shelf gaps we are trying to close.")

add(P3, 1, "Finance Business Partner", "AI", "turn",
    "I support the mandate, but the stop-loss mechanism must be operationally binding, not merely documented. I need each pilot region to have an agreed baseline, control market, payback calculation, and decision thresholds before launch. The \u22642 refill-cycle hardware payback and week-seven incremental contribution test must be applied consistently. If a region breaches its threshold, I need explicit authority to recommend stopping it without discretionary override. I also need Sales and Operations to report actual sell-through, inventory, and acquired households quickly enough for Finance to make decisions before losses accumulate.")

add(P3, 1, "Product Head", "Human", "turn",
    "To The regional Sales manager : I do appreciate and agree with the points you put up, Coming to your first point. We need to have to regions one treatment region and one control region. We need a control region, basically the regions which don't get the free machine and bundle to have a reference measure of the benefit that the bundle is actually having. However for the control regions we will plan something in terms of their targets and margins to see if they feel less deprived. The territory list has been set up by proper planning using past records of sales and demand in those regions, I will share the list and reason with you by the end of this week. Coming to the next point about mandatory training about counterfeit identification training so yes we have already spoken to specialised institute who will come and conduct a detailed workshop about how to identify counterfeits and to tackle with them. Post that we will shared a well documented process of catching counterfeits and also an escalation matrix who will help them out in case they catch a counterfeit and make them aware of the correct ownership of the same. To brand/Marketing manager : Yes I do agree with both of your point and we had a discussion around this during our meeting with the CEO, CTO etc. So we were very clear that the free machine will just be a starting point in the sale and not a norm. We have to very clear with our words/campaigns that we don't portray it as life time free offer. incase we see any of our campaigns going in that direction or we are portraying ourself then please reach out to me so we can catch it early and make the changes. Coming to your second point about maturity of the campaign, yes! I do understand that maturity and growth phase is often a time consuming aspect so we will have a separate discussion with finance and marketing team together to plan how the measurement will be done for this case. Rest be assured that there will be no unrealistic or unjust things put forward. To supply chain & Operations manager : yes you are correct we need to have a full proof plan about capacity planning and how we will tackle the demand mismatch during phases of high demand and low supply. What i have though is we will plan based on the low distance and demand from regions which are near the high demand region and transfer stocks from there to here. Also yes the two weeks plan will be correctly followed and no change in it will be there. We will make sure the rule is always followed and its locked for now. To finance Business Partner : I do understand your concern about the stop loss mechanism however we need discuss few things. As we know during a launch of a new campaign the growth phase is usually slower compare to the rest of the phases so I would explicitly want you to follow a trend rather than an absolute numbers. However we will follow the (<=2 refill cycle) metric. We do understand that by 90 days the customer should ideally come for two purchases and if it is not so then probably the net customer acquisition was a loss. For the week 7 incremental contribution I would like to discuss with both you and marketing team together to decide how we can fix on that number. Also you will have the discretion to stop the campaign however before that I would you to present me with hard facts so that it does not seem like a personal bias decision. I want us to work together rather than having you as an autocratic decision making. Also I would make sure the correct inventory numbers and household numbers are updated to you in near real time for you to derive insights.")

# Round 2
add(P3, 2, "Regional Sales Manager", "AI", "turn",
    "The control-region logic is clear, but I need protection against distributor frustration becoming a commercial problem. \u201cTargets and margins\u201d cannot remain a future discussion; distributors need the mechanism before launch. Also, the counterfeit workshop is useful, but field teams need something faster than a detailed process when standing in front of a distributor. Can Technology provide an authentication checklist or tool alongside the training? Finally, if the territory list is shared only at week-end, we lose preparation time. I need the list, allocation, and communication plan locked early enough to execute without confusion.")

add(P3, 2, "Brand/Marketing Manager", "AI", "turn",
    "I agree with the communication guardrails, but asking teams to \u201creach out if something goes wrong\u201d creates reactive governance. We need pre-approved campaign language, visual guidelines, and a rapid approval mechanism before anything reaches market. On measurement, I support a joint Finance-Marketing discussion, but we cannot allow flexibility to become indefinite measurement. We need leading indicators for early weeks\u2014safety-message recall, redemption behavior, and initial refill intent\u2014while keeping the 60-day repeat-purchase metric intact. I need a clearly documented measurement calendar before launch, including which metrics can trigger intervention and which require maturation time.")

add(P3, 2, "Supply Chain & Operations Manager", "AI", "turn",
    "The proximity-based stock transfer idea is sensible, but distance alone cannot determine allocation. A nearby region may have insufficient safety stock itself or different demand volatility. We need a formal redistribution hierarchy based on available contingency inventory, forecast variance, replenishment lead time, and regional criticality. I also need clarity on who authorizes emergency transfers; otherwise, valuable hours disappear in approvals. Your two-week replenishment commitment is acceptable, but maintaining two weeks of contingency stock \u201cat all times\u201d means the initial production plan must explicitly budget that buffer. I need those assumptions locked before launch.")

add(P3, 2, "Finance Business Partner", "AI", "turn",
    "I agree that launch trajectories should be interpreted through trends, but we cannot replace thresholds with subjective interpretation. The \u22642 refill-cycle payback remains non-negotiable, while week-seven contribution needs a jointly agreed methodology. I propose Finance and Marketing define the metric before launch, including the control baseline and treatment of early-stage effects. On stopping a region, my concern is not autonomy; it is governance. I need a documented escalation sequence: threshold breach, evidence pack, Product Head review, and decision deadline. Real-time household and inventory data will help, but data quality and reconciliation also need ownership.")

add(P3, 2, "Product Head", "Human", "turn",
    "To Regional Sales manager : So yes I do agree managing agitation on the ground is a different ball game. So I have two things in mind. I was thinking of incorporating a sale based incentive option for the control regions such that it can keep them motivated. For regions were already have most of the market and increasing sales is tough I was planning to have very minute (0.5%) margin increase for the distributors. However I will confirm these two points to you by next 48 hrs. For the next wave 2 treatment regions I will go ahead with those control regions which have performed the best during this control phase. By this way I can be transparent with my allocation. I will take only those metrics which show actual performance such as considering percentages where absolute numbers maybe unfair etc. For the counterfeit capture point I have to check with the packaging and factory and IT team to see if a barcode scanning app which can run on phones can be built so that on the field people can scan the bar code for the conformity. I will check the feasibility and confirm it with you by 48 hours. I will try to share the list with you as soon as possible however you know i am stuck with so many things. I will share it with you day after tomorrow mostly. To Brand Manager : I understand your concern regarding the white space we have kept wrt to reach out to me so Lets just try to set few ground rules. Firstly it needs to be clearly mentioned that all the promotion of the free machine is for a very limited time and in limited geography and this message must set very clearly and in a way that people do understand. I would also like our sales guys to tell the shopowners to verbally communicate this to the consumers while they are purchasing. When we are showing any ads we need to make sure that the idea of limited time offer is very clearly communicated. There should not be any marketing gimmick involved in this process. We need to get these ads checked by me or in absence I will mention the right person who needs to check the ad campaigns so that we can be proactive instead of reactive. For the joint meeting i feel when both the teams discuss it together we can set out the rules and terms and condition we can put forward and not be at any heuristics. I think we need to have a dedicated dashboard which can measure in realtime the day to day activities and show any real time changes and insights. I will talk to the IT team and check the feasibility of this implementation. To Supp & Ops. Manager : I like the metrics about refill you put forward like available contingency inventory, forecast variance, replenishment lead time, and regional criticality. However you must have noticed that I mentioned distance as one of the factor not an exhaustive list. I would have definitely discussed with you before discussing the factors. So yes we will consider these. Next about the approval flow, I have thought of having a normal flow which might go through approval flow of me and the procurement head and the manager of that region. However another will be a emergency flow which will a quick one man approval (me) as i will be heading this pilot. So yes my continuous attention will be there. In my absence i will mention the next best person who will manage it. The planning aspect has already been thought of and has been communicated to the manufacturing and planning team both. To finance business partner : Yes I agree with you and be assured that <=2 refill cycle is non negotiable. I have planned and already communicated with marketing team that a joint meeting and all the hard number and metrics will be set up there. On governance: I'm adopting your sequence as the formal process: threshold breach, evidence pack, my review, decision deadline. I have kept a short review decision so losses don't add up. In terms of data ownership, the operations team has to take the ownership of the data however the validation will stay with you. So incase of any mismatch in any stage we can have necessary accountable team. and not spend time finding the right stake holder")

# Round 3
add(P3, 3, "Regional Sales Manager", "AI", "turn",
    "I can work with the control-region approach, but I need the commercial protections confirmed within the 48-hour window you committed to. The incentive mechanism and proposed 0.5% margin adjustment need Finance validation so distributors understand exactly what they receive. I also support using control-region performance to inform Wave 2, provided the selection criteria are published upfront and measured consistently. The barcode solution could materially improve field authentication, but until Technology confirms feasibility, we still need the manual protocol as the launch baseline. My blocking risk is now mainly timing: territory lists, distributor communication, and authentication readiness must be locked before deployment.")

add(P3, 3, "Brand/Marketing Manager", "AI", "turn",
    "I am aligned with the communication direction, particularly the requirement that limited duration and geography are explicit rather than implied. However, I want the approval mechanism formalized rather than dependent on individual availability. The dashboard is useful, but it should separate leading indicators from mature outcomes so we don't confuse campaign execution with customer behavior. I need the joint Finance-Marketing session to establish the measurement calendar, definitions, and escalation rules before launch. If those are documented and the creative approval gate is operational, I have no fundamental blocker. My remaining concern is ensuring salespeople communicate consistently rather than improvising the offer.")

add(P3, 3, "Supply Chain & Operations Manager", "AI", "turn",
    "I am operationally aligned, provided the planning assumptions already communicated to Manufacturing and Planning are frozen for the initial pilot. The emergency one-person approval through you gives us a practical way to respond to demand spikes without losing time, while the backup owner addresses your absence. I want one additional control: every emergency transfer should be logged against the same inventory and forecast criteria we use for normal allocation. That preserves speed without losing traceability. With contingency stock, replenishment lead time, forecast variance, regional criticality, and proximity incorporated into the allocation logic, I no longer see a blocking supply-side issue.")

add(P3, 3, "Finance Business Partner", "AI", "turn",
    "I am aligned with the governance structure: threshold breach, evidence pack, Product Head review, and a short decision deadline. Keeping the \u22642 refill-cycle payback requirement non-negotiable gives us financial discipline while allowing the growth trajectory to be assessed appropriately. I also accept Operations as the primary data owner and Finance as the validation layer, provided reconciliation happens before performance decisions. My remaining requirement is that the joint Finance-Marketing session produces a signed-off definition for the week-seven incremental contribution metric and control baseline. If that is completed before launch, I am operationally aligned and prepared to enforce the stop-loss without discretionary overrides.")

add(P3, 3, "Product Head", "Human", "turn",
    "To the Regional Sales Manager : Yes I do understand the concern with timelines and the schedule. However rest be assured we won't rush and put unrealistic pressure. I am believing that if we work together as an enterprise we will pull this off. However coming to your particular points, yes the numbers will be validated with finance team and reach out to you in next 24 hours. The choice of next treatment regions will be done in an open meeting with the correct stake holders and the reports will be shared. As i have told previously that a manual guidelines and proper training will be shared with the ground staff so they can start with it. The technology team has been updated with the requirements and we will get an update by end of today. so we are in right track there. We will not rush it to make it a success, we just hope proper collaboration and that we are on same page with each other. To the Brand/marketing Manager : The sign off is formalised and i will talk and send the name of my back up by end of today. While making the dashboard all these points and if you have any additional points will be taken care of and be finalised on your approval. The marketing and finance meeting will be scheduled tomorrow so that both the teams can get time to prepare and all the things numbers and rules will be finalised for sure. i will ensure the sales guys have a sales receipt so that they can read the same to the sellers instead of improvising and we will try to get these to the sellers as well so that they also don't mix it up. To the Supp & Ops Manager : Yes, the emergency transfer will be logged against the same inventory and forecast criteria we use for normal allocation so that it can be a standardized process instead of us having rules. So yes I hope we can make this thing work really well together. To finance business partner : Yes as communicated to marketing team the joint meeting will be held tomorrow and we will finalise all the numbers and metrics so that we can be on the same page. I hope all of us can work together, with the right mindset and make this success. We can contribute, collaborate and make this a success. Hope we are all on the same page, Thank you to each one of you")

# ============ ANCHOR ROW 31: FINAL CEO MANDATE (Phase 2 capstone) ============
add(P2, 3, "CEO", "AI", "mandate",
    "My final order is therefore clear. We will run a controlled monsoon penetration blitz using the free-machine three-refill bundle as the immediate growth lever. The launch will be phased by region, gated by supply, measured against control markets, and governed by Finance's payback and stop-loss thresholds. Marketing will lead safety-and-value communication; Operations will own readiness; Technology will own compliance and authentication. We will file the 55-night change immediately but will not commercialize that claim before approval. Scale follows evidence, not enthusiasm. Our objective is durable household conversion from illicit incense, while protecting cash flow, compliance, supply reliability, and Goodknight's trust. Board Decision: APPROVE THE FREE-MACHINE PENETRATION PILOT; DEFER THE 55-NIGHT PACK UNTIL REGULATORY CLEARANCE.")

# ============ ANCHOR ROW 32: CLOSING STATEMENT (Phase 3 capstone, mirrors row 31) ============
# Same content as row 30 (Product Head's Round 3 closing reply), re-tagged as the
# debate's closing statement -- symmetric with row 31 (CEO mandate = Phase 2's
# closing statement), not the scorecard, which lives in the Criterion_Scores /
# Overall_Scores sheets instead.
add(P3, 3, "Product Head", "Human", "closing_statement",
    "To the Regional Sales Manager : Yes I do understand the concern with timelines and the schedule. However rest be assured we won't rush and put unrealistic pressure. I am believing that if we work together as an enterprise we will pull this off. However coming to your particular points, yes the numbers will be validated with finance team and reach out to you in next 24 hours. The choice of next treatment regions will be done in an open meeting with the correct stake holders and the reports will be shared. As i have told previously that a manual guidelines and proper training will be shared with the ground staff so they can start with it. The technology team has been updated with the requirements and we will get an update by end of today. so we are in right track there. We will not rush it to make it a success, we just hope proper collaboration and that we are on same page with each other. To the Brand/marketing Manager : The sign off is formalised and i will talk and send the name of my back up by end of today. While making the dashboard all these points and if you have any additional points will be taken care of and be finalised on your approval. The marketing and finance meeting will be scheduled tomorrow so that both the teams can get time to prepare and all the things numbers and rules will be finalised for sure. i will ensure the sales guys have a sales receipt so that they can read the same to the sellers instead of improvising and we will try to get these to the sellers as well so that they also don't mix it up. To the Supp & Ops Manager : Yes, the emergency transfer will be logged against the same inventory and forecast criteria we use for normal allocation so that it can be a standardized process instead of us having rules. So yes I hope we can make this thing work really well together. To finance business partner : Yes as communicated to marketing team the joint meeting will be held tomorrow and we will finalise all the numbers and metrics so that we can be on the same page. I hope all of us can work together, with the right mindset and make this success. We can contribute, collaborate and make this a success. Hope we are all on the same page, Thank you to each one of you")

df = pd.DataFrame(rows)

# ============ SHEET 2: CRITERION_SCORES ============
crit_rows = []

def crit(debate, persona, criterion, score, verdict):
    crit_rows.append({"debate": debate, "persona": persona, "criterion": criterion, "score": score, "verdict_text": verdict})

# Phase 2 -- Board's Final Evaluation Report (unchanged from original run)
crit(P2, "CEO", "Relevance to department needs", 9, "Directly attacks the penetration problem while protecting enterprise-level priorities.")
crit(P2, "CEO", "Practical knowledge/feasibility", 8, "Feasible if regional pilots, supply gates and compliance controls are genuinely enforced.")
crit(P2, "CEO", "Novelty of approach", 8, "The sequencing of commercial acquisition and regulatory pack change creates a more disciplined penetration model.")
crit(P2, "CEO", "Implementation timeline realism", 8, "The bundle can move quickly, while the 55-night lever is deliberately decoupled from the monsoon launch.")
crit(P2, "CEO", "Potential overall success", 9, "Strong potential to convert illicit-stick users without committing the company to irreversible economics.")
crit(P2, "CMO", "Relevance to department needs", 9, "Directly supports rural household penetration and brand trust.")
crit(P2, "CMO", "Practical knowledge/feasibility", 8, "Marketing execution is manageable if messaging authority is protected.")
crit(P2, "CMO", "Novelty of approach", 8, "Reframes a promotion as a safety-and-value acquisition strategy rather than discounting.")
crit(P2, "CMO", "Implementation timeline realism", 9, "Regional pilots fit the pre-monsoon urgency better than waiting for every lever.")
crit(P2, "CMO", "Potential overall success", 9, "Strong likelihood of building trial and potentially habit if communication is executed well.")
crit(P2, "CFO", "Relevance to department needs", 9, "Protects Gold Flash's economics while allowing measured investment.")
crit(P2, "CFO", "Practical knowledge/feasibility", 9, "Pilot, control groups, payback and stop-loss mechanisms are implementable.")
crit(P2, "CFO", "Novelty of approach", 7, "Financial gating is disciplined but not particularly novel.")
crit(P2, "CFO", "Implementation timeline realism", 8, "The staged approach avoids forcing an economically irreversible decision before monsoon.")
crit(P2, "CFO", "Potential overall success", 8, "Attractive if repeat purchase and hardware payback meet thresholds.")
crit(P2, "COO", "Relevance to department needs", 9, "Directly incorporates manufacturing and distribution constraints.")
crit(P2, "COO", "Practical knowledge/feasibility", 8, "Regional gating makes the plan substantially more executable.")
crit(P2, "COO", "Novelty of approach", 8, "Treating operational readiness as a scaling gate strengthens the penetration strategy.")
crit(P2, "COO", "Implementation timeline realism", 7, "Monsoon creates a compressed window and hardware capacity remains a material risk.")
crit(P2, "COO", "Potential overall success", 8, "Good prospects provided inventory is positioned before demand accelerates.")
crit(P2, "CTO", "Relevance to department needs", 9, "Separates the regulatory pack change from the lower-risk commercial bundle.")
crit(P2, "CTO", "Practical knowledge/feasibility", 8, "Compliance and authentication gates are feasible if empowered early.")
crit(P2, "CTO", "Novelty of approach", 8, "Dual-track commercial/regulatory sequencing is strategically sound.")
crit(P2, "CTO", "Implementation timeline realism", 9, "Avoids assuming that regulatory approval will arrive within the monsoon window.")
crit(P2, "CTO", "Potential overall success", 8, "Strong if the company maintains absolute discipline around unapproved claims.")

# Phase 3 -- Final Execution Evaluation Report (numeric-KPI re-run)
crit(P3, "Regional Sales Manager", "Clarity of Mandate", 9, "The treatment/control logic, phased rollout, and counterfeit requirements were clearly communicated.")
crit(P3, "Regional Sales Manager", "Operational Feasibility", 8, "Execution is feasible, with manual authentication available while the technology solution is assessed.")
crit(P3, "Regional Sales Manager", "Resourcing & Timeline Realism", 7, "Several commitments depend on tight 24-48 hour timelines and cross-functional responses.")
crit(P3, "Regional Sales Manager", "Cross-Functional Coordination", 9, "Strong emphasis on Finance validation, Technology support, and stakeholder involvement in Wave 2 selection.")
crit(P3, "Regional Sales Manager", "Risk-Discipline / Change-Readiness", 8, "The Product Head avoided rushing the rollout while maintaining clear execution requirements.")
crit(P3, "Brand/Marketing Manager", "Clarity of Mandate", 9, "The limited-time/limited-geography positioning and safety-value narrative were explicitly reinforced.")
crit(P3, "Brand/Marketing Manager", "Operational Feasibility", 8, "Formal creative sign-off, standardized sales communication, and dashboarding create a workable operating model.")
crit(P3, "Brand/Marketing Manager", "Resourcing & Timeline Realism", 8, "The joint Finance-Marketing meeting and dashboard introduce dependencies, but the Product Head has assigned concrete next steps.")
crit(P3, "Brand/Marketing Manager", "Cross-Functional Coordination", 9, "Finance, Marketing, Sales, IT, and Product leadership are being brought into the measurement and communication process.")
crit(P3, "Brand/Marketing Manager", "Risk-Discipline / Change-Readiness", 8, "The approach reduces communication drift and avoids positioning the offer as a permanent entitlement.")
crit(P3, "Supply Chain & Operations Manager", "Clarity of Mandate", 8, "Pilot planning and contingency principles are clear, although allocation rules still require detailed operationalization.")
crit(P3, "Supply Chain & Operations Manager", "Operational Feasibility", 9, "Forecast variance, inventory, replenishment, regional criticality, and proximity are incorporated into the transfer logic.")
crit(P3, "Supply Chain & Operations Manager", "Resourcing & Timeline Realism", 8, "Manufacturing and planning teams have already received the requirements, reducing launch uncertainty.")
crit(P3, "Supply Chain & Operations Manager", "Cross-Functional Coordination", 9, "Normal and emergency transfer flows have defined ownership and escalation.")
crit(P3, "Supply Chain & Operations Manager", "Risk-Discipline / Change-Readiness", 8, "Emergency transfers retain the same underlying inventory and forecast controls rather than creating a parallel unmanaged process.")
crit(P3, "Finance Business Partner", "Clarity of Mandate", 9, "The <=2-refill-cycle requirement and stop-loss governance remain explicit.")
crit(P3, "Finance Business Partner", "Operational Feasibility", 8, "The evidence-pack and review process is workable, subject to timely data reconciliation.")
crit(P3, "Finance Business Partner", "Resourcing & Timeline Realism", 8, "The Finance-Marketing session provides a defined mechanism to settle the remaining measurement methodology.")
crit(P3, "Finance Business Partner", "Cross-Functional Coordination", 9, "Operations owns data while Finance validates it, creating explicit accountability.")
crit(P3, "Finance Business Partner", "Risk-Discipline / Change-Readiness", 9, "The Product Head preserved the stop-loss mechanism and did not allow collaboration to become an excuse for ignoring thresholds.")

crit_df = pd.DataFrame(crit_rows)

# ============ SHEET 3: OVERALL_SCORES ============
overall_rows = [
    (P2, "CEO", 8.4), (P2, "CMO", 8.6), (P2, "CFO", 8.2), (P2, "COO", 8.0), (P2, "CTO", 8.4),
    (P2, "Board Average", 8.32),
    (P3, "Regional Sales Manager", 8.0), (P3, "Brand/Marketing Manager", 8.5),
    (P3, "Supply Chain & Operations Manager", 8.5), (P3, "Finance Business Partner", 8.5),
    (P3, "Simulation Overall", 8.4),
]
overall_df = pd.DataFrame(overall_rows, columns=["debate", "persona", "overall_score"])

out = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_NLP_Input_v2.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Transcripts", index=False)
    crit_df.to_excel(writer, sheet_name="Criterion_Scores", index=False)
    overall_df.to_excel(writer, sheet_name="Overall_Scores", index=False)

print("Total transcript rows:", len(df))
print(df.groupby(["debate", "row_type"]).size())
print()
print("Criterion_Scores rows:", len(crit_df))
print("Overall_Scores rows:", len(overall_df))
print()
print(df[["turn_id", "debate", "round", "speaker_role", "speaker_type", "row_type", "word_count"]].to_string())

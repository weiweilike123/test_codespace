Dynamic Specialization via Dual-Domain Adaptation: A Unified Framework for Human-Machine Vision Coding

Abstract摘要
随着智能应用的爆发式增长，面向多任务应用（涵盖人类感知与机器视觉）的图像编码得到了的广泛研究。然而，现有的方法或依赖于多套独立的编解码器对，导致了高昂的参数与码率开销 ；或采用统一表示而在静态权衡（static trade-off）下面临多目标优化的根本性挑战，进而导致了系统性的语义鸿沟（关键语义可判别性受抑）与保真度鸿沟（高频结构细节丢失）。**为此，我们提出了动态特化（Dynamic Specialization）框架。该框架集成于现有学习型压缩模型，通过在一体化（all-in-one）架构内实现任务自适应的计算图重配以解决上述冲突。**具体而言，我们设计了一种潜变量-信号解耦架构，包含两个条件激活的自适应适配器，位于特征域的LSSP（潜在空间语义引导机制），用于在解码侧动态重塑量化潜变量以弥合语义鸿沟；以及位于信号域的HFR-Swin（层次化高频修复网络），利用非局部建模能力以零额外比特开销补偿高频残差，弥合保真度鸿沟。我们利用共享的感知主干，并采用两阶段优化策略来解耦冲突目标。在复用共享主干的基础上，仅需微调极少量任务特定参数，无需对模型进行重训练。实验结果表明，该框架在人类视觉与机器分析任务上的性能均优于现有方法。在低码率ImageNet分类任务中，实现了1.69%的Top-1准确率提升与35.23%的BD-Rate节省；在Kodak和DIV2K数据集的低失真重建任务中，取得了1.15 dB的PSNR增益。这些结果充分验证了所提动态特化方法在解耦多目标冲突方面的有效性。

关键字：人机协同视觉编码 (HVC)，动态特化，多目标优化，语义鸿沟，高频修复

Introduction引言：
随着移动互联网和智能感知设备的广泛应用，图像数据在自动驾驶、智能安防和多模态分析等场景中呈爆发式增长[1]。人类视觉需求与机器视觉需求又常常交织在一起，人类视觉侧重于低失真与高感知质量，而机器视觉则更加注重语义信息的保真和任务特定的特征提取。为了在有限带宽下传输图像，同时满足人类视觉的低失真需求和机器视觉对语义信息的高度依赖，如何设计统一且高效的图像编码框架成为一个重要研究课题。

传统图像编码方法往往为不同的视觉任务设计独立的编解码器对[2, 4, 5]。这种"独立编码"范式虽然能针对特定任务进行深度优化，但也带来了显著的参数冗余、存储开销与带宽消耗。为缓解此问题，可伸缩编码[6, 7]被提出，但在不同任务的特征表示之间进行有效分层且不引入信息冗余，仍是一个极具挑战性的技术难题。因此，研究范式逐渐转向了"统一模型"。这类方法通过共享编码器乃至解码器，将所有任务映射到一个统一的、紧凑的潜在表示。这种范式虽然显著提升了参数与带宽效率，但创造了一个更棘手的新问题：多目标优化的内在冲突[15, 16]。模型被迫在一个共享的潜在空间中，为多个相互冲突的目标（比如，HV（人类视觉）的感知质量 vs. MV（机器视觉）的语义准确性 vs. HV的像素保真度）寻找一个静态妥协点[17]。

然而，这种"静态权衡"范式构成了当前人机协同编码框架的系统性瓶颈。该瓶颈在两个关键维度上造成了性能损伤：（1）语义鸿沟（Semantic Gap）：面向感知质量优化的潜变量往往抑制了关键的语义可判别性，导致机器视觉任务（如分类）在低码率下性能显著下降；（2）保真度鸿沟（Fidelity Gap）：同一感知优化过程倾向于惩罚高频结构细节，导致模型在像素级保真度任务（如PSNR）上表现不佳。

为系统性地解决上述两大鸿沟，本文提出了一种基于潜变量-信号解耦的动态特化（Dynamic Specialization via Latent-Signal Decoupling） 框架。该框架严格遵循"统一模型"范式，摒弃了传统的静态权衡策略。通过引入两个由任务指令条件激活的自适应适配器，我们实现了解码侧计算图的按需重配，从而在不改变共享表示的前提下，成功解耦了相互冲突的任务需求。具体而言，针对机器视觉，我们在特征域引入了潜在空间语义引导机制（Latent Space Semantic Preservation, LSSP），通过主动语义重塑来增强特征的可判别性；针对人类视觉，我们在信号域引入了基于Swin Transformer的层次化高频修复网络（Hierarchical High-Frequency Restoration Network, HFR-Swin），利用非局部建模能力补偿结构残差。

综上，本文的主要贡献包括：

提出了一种基于双域自适应的动态特化（Dynamic Specialization via Dual-Domain Adaptation） 框架。该框架通过在特征域和信号域分别部署条件激活的适配器，从根本上解决了统一编码中的内在优化冲突，打破了"静态妥协"的性能边界。
设计了LSSP (潜在空间语义引导机制)，一个由TQ-SAM（解码器侧增强）和MSH（直接梯度监督）构成的特征域协处理器，专用于解决机器视觉分类任务中的"语义鸿沟"。该机制通过"主动语义编码"，在低码率范围内显著提升了分类准确率，其性能展现已超越现有先进方法 。
设计了HFR-Swin，一个信号域协处理器。它通过"非局部高频补偿"，即Swin Transformer[18]的非局部架构与专用的"高频域闭环"损失 () 的协同，以零码率开销精准修复了高频结构，显著缩小了"保真度鸿沟"，在低失真任务上取得了显著PSNR增益。
2. 相关工作

近年来，面向人机协同的图像编码作为智能媒体技术的前沿交叉领域，已成为学术界和工业界共同关注的热点。其核心目标是设计能够生成单一、紧凑码流的编码框架，该码流既能为人类视觉系统重建高主观质量的图像，又能为下游的机器视觉任务提供富含关键语义信息的特征表示。这一目标的实现需要在信息论的率失真框架下，对人类感知与机器智能这两个维度迥异的目标进行协同优化。为实现这一目标，学术界与工业界已探索出多种技术范式，根据其系统架构的演进，大致可归纳为面向多任务的独立编码方法、基于统一特征表示的编码方法以及一体化通用编码模型三个阶段。

编解码器

Figure 1: Paradigm comparison for multi-task coding.

2.1 面向多任务的独立编码方法 (Separate Coding Methods)

面向多任务的独立编码方法（Separate Coding Methods for Multi-task）是解决人机协同需求最直观的途径，该范式为每一个独立的任务，无论是面向人类视觉的保真度或感知质量，还是面向特定机器视觉的分析任务，都分别设计并优化一套专属的端到端编解码器对，如图2-a所示。

这种方法的优势在于其优化目标单一且明确，易于实现各个子任务的率失真（Rate-Distortion）性能最优化 。例如，Le等人[2]和Chamain等人[3]均对面向机器任务的端到端学习型压缩方法进行了开创性研究。近期，Song等人[4]提出的SFT（Spatially-adaptive Feature Transform）方法通过引入空间自适应特征变换来精细化调整比特分配，为特定任务优化质量图以达到最佳性能。Chen等人[5]则在他们的TransTIC模型中，创新性地利用了视觉提示调整（Visual Prompt Tuning, VPT）技术进行任务专属的优化。然而，其固有的缺陷也极为显著：为支持多个任务，系统需要维护多套独立的模型参数并生成多个独立的码流，这导致了巨大的参数开销和码率消耗，在存储和带宽资源受限的实际应用场景中缺乏可行性 。为了缓解码流的冗余问题，部分研究转向可伸缩编码的思路，通过分层设计将面向不同任务的码流嵌入一个可伸缩的比特流中，如Hu等人[6]和Choi与Bajić[7]的工作所示。尽管这种方式提升了码流组织的效率，但在不同任务的特征表示之间进行有效分层且不引入信息冗余，仍然是一个极具挑战性的技术难题。尽管这种方式提升了码流组织的效率，但在不同任务的特征表示之间进行有效分层且不引入信息冗余，仍然是一个极具挑战性的技术难题 。

2.2 基于统一特征表示的编码方法 (Unified Feature Representation)

为了解决上述独立编码方法的冗余问题，研究者们提出了共享编码器，旨在缓解独立编码范式所带来的严重冗余问题。这类方法的核心思想是共享一个通用的编码器，将输入图像映射到一个统一且紧凑的潜在特征空间，生成一种任务无关的中间表示。该压缩后的特征表示被传输至解码端，再由多个并行的、针对特定任务的解码器进行处理，分别重建出供人眼观察的图像或直接服务于下游的机器视觉模型，如图2-b所示。例如，Feng等人[8]的工作致力于直接压缩某个视觉骨干网络（Vision Backbone）的中间层特征，并将其作为一种通用表示进行传输，实现了编码器的共享。Duan等人[9]则设计了一个即插即用的适配器模块，以桥接压缩后的表示与现有的视觉模型，但其最优性能仍需对骨干网络进行联合优化。最近，Li和Zhang[10]提出使用一个语义增强网络来提升分析任务的精度，进一步验证了统一特征的潜力。

此类方法通过共享编码器，显著降低了系统的参数规模和计算复杂度。然而，其并未从根本上解决问题，因为在解码端依然保留了多个专用的解码器或任务模块，导致参数冗余的问题依然存在 。更重要的是，为了在特定任务上取得最优性能，这类方法往往需要对整个视觉骨干网络进行联合优化，这使得模型训练过程变得复杂且难以扩展。

2.3 统一模型（Unified Model）

统一模型（Unified Model）是当前该领域最具前景和挑战性的研究方向，其终极目标是构建一个完全一体化的编解码架构 。该模型仅依赖单一的编码器和单一的解码器，即可通过解析单一码流，灵活地重建出适应不同任务需求的图像，如图2-c所示。当前主流的技术路线包括条件生成与残差预测。这些技术通过引入任务相关的控制信号来动态调制解码过程，从而在无需改变模型结构的情况下，实现输出结果在不同目标（如高保真度与高感知质量）之间的平滑过渡。例如，Agustsson等人[11]提出的MRIC模型和Iwai等人[12]的CRDR模型，通过开发超参数条件化模块来动态调制解码器的转换过程，使用户能够在不同的重建目标间进行控制。而Ghouse等人[13]和Korber等人[14]的工作则采用了残差预测的思路，即先用一个基础模型重建图像，再利用额外的模块来预测并添加面向特定任务目标的残差信息。尽管这类方法在模型统一性上取得了重要进展，但它们普遍面临着一个核心挑战，即多目标优化的内在困难，正如Sener和Koltun[15]在多任务学习领域所指出的那样。由于模型需要在一个统一的潜在表示空间内，为多个可能相互冲突的任务寻找一个精确的帕累托前沿（Pareto Front），这使得优化过程极为复杂。Gao等人[16]对面向多任务的图像压缩进行研究时也发现，联合优化往往导致各任务性能的折衷。

这一系列挑战促使研究者们思考更为高效的解决方案，从而催生了如Zhang等人[17]提出的MPA（Multi-Path Aggregation）这类在网络结构层面进行创新的工作。然而，尽管 MPA 通过多路径聚合在一定程度上缓解了任务冲突，但其本质仍是一种"静态路径选择"（Static Path Selection）策略。它受限于预定义的特征流向，缺乏在解码端对已量化的潜在表示进行"主动语义重塑"（Active Semantic Reshaping）的机制，同时也未能显式建模以补偿感知优化所致的高频结构损失。这种"静态妥协"使得模型在极低码率下的语义可判别性与高保真重建任务上仍面临难以逾越的性能天花板。鉴于此，本文提出了一种"双域自适应"策略。我们冻结感知主干，并引入条件激活的适配器（LSSP 和 HFR），分别在特征域主动进行了语义增强，在信号域进行了显式修复，从而解耦并突破这一多目标优化的僵局。

3. Method方法

总体架构
本文提出的 MTC-HVM 框架（如图 2 所示）采用了一种先进的 Transformer 编解码架构作为其感知主干[19, 20]。该主干网络采用两阶段训练策略：首先通过面向人类感知质量的预训练（Stage-1）构建统一的潜在表示；随后在第二阶段（Stage-2）通过"多路径聚合（Multi-path Aggregation）"机制，在解码侧通过加权聚合共享的"主路径"特征与任务特定的"侧路径"特征，以实现对不同任务表示的初步适配针对特定任务进行微调。然而，这种以感知为导向的优化（LPIPS/GAN）与另外两个任务（即机器视觉的语义保真度与人类视觉的信号保真度）之间，存在着固有的性能权衡（Inherent Performance Trade-off）。现有的方法如 MPA [17] 虽然试图通过"静态妥协"（Static Compromise）的轻量级路径来缓解这一冲突，但其本质上仍受限于共享潜在表示的性能天花板，难以实现真正的多目标解耦。

为解决这一问题，本文提出了一种"动态特化"（Dynamic Specialization）架构。我们在保留感知优化主干网络的基础上，创新性地集成了两个功能正交、由任务指令条件触发的专用协处理器（Specialized Co-Processors）。这两个协处理器分别针对 HVC 中的两大核心矛盾进行了定制化设计。其中LSSP（潜在空间语义引导机制）作为特征域激活的协处理器，它专用于消弭"感知-语义冲突"（详见 3.2 节）；而HFR-Swin（层次化高频修复网络）作为信号域激活的协处理器，它专用于化解"感知-保真度冲突"（详见 3.3 节）。这种"通用主干 + 专用协处理器"的架构设计，赋予了模型根据任务指令动态重配计算路径的能力，从而在一个统一的框架内实现了对 HVC 核心权衡目标的有效解耦（Decouple）。

论文主架构

Figure 2. The overall architecture of the proposed Dynamic Specialization Framework.Built upon a shared Transformer-based backbone, the framework dynamically reconfigures its decoding path based on the task instruction. It activates the LSSP (Latent Space Semantic Preservation Mechanism) in the feature domain for machine vision, or the HFR-Swin (Hierarchical High-Frequency Restoration Network) in the signal domain for human vision.

潜在空间语义引导机制 (LSSP)
LSSP机制旨在有效弥合统一模型[17]在机器视觉（MV）任务上面临的"语义鸿沟"问题。其核心思想是，在解码器侧，对潜变量 进行动态的、面向任务的语义重塑与强化。LSSP框架由两个功能上协同的组件构成：任务-质量感知的注意力网络 (TQ-SAM) 作为"潜变量增强器"，负责根据任务指令和质量先验（）生成语义增强的潜变量 ；而内置多任务语义头 (MSH) 则作为"监督锚点"，直接在 上计算任务损失。这种设计的精妙之处在于，MSH构建了一个从下游任务损失（详见3.4.1节）到TQ-SAM直接的优化通路，它绕过了传统方法中间接的、基于像素重建的监督，实现了压缩表示与下游任务性能的一体化联合优化。

任务-质量感知的注意力网络 (TQ-SAM)
TQ-SAM作为LSSP机制的核心，负责将通用潜变量 动态地转化为对机器视觉分类任务更优的增强型潜变量 [22]。如图3所示，TQ-SAM的核心是一个三阶段自适应调制级联（Three-stage Adaptive Modulation Cascade），它接收通用潜变量 和质量嵌入向量 （由离散质量档位 经过q_embed模块获得），旨在生成一个针对分类任务和目标质量 进行了深度优化的增强潜变量 。

级联调制遵循一个"从粗到细"的语义精炼逻辑。第一阶段：质量感知的全局通道调制[21]。如图3中的Quality-Aware SE Module所示。首先对 进行全局平均池化（GAP）以获取通道统计量，并通过一个小型MLP生成初步的通道权重 。关键在于，我们利用质量嵌入 生成FiLM（Feature-wise Linear Modulation）[23]参数 , ，并如下式所示对通道权重进行非线性重标定，使模型能根据目标码率动态地"放大"关键语义通道，得到通道增强的潜变量 ：

其中 为逐元素乘法， 是一个随质量 变化的通道退火系数。

第二阶段是多尺度的空间聚焦。在潜变量 经过全局通道重标定为 后，级联的第二级（MultiScaleSpatialAttention）转而处理空间维度。如图3所示，该模块并行使用三个具有不同空洞率（Dilation Rate）的深度可分离卷积（）[24]来捕捉多尺度上下文信息，并融合成一个精细的空间注意力图 。这一步使模型能够在"正确的通道"上，进一步聚焦于"正确的空间区域"，得到空间增强的潜变量 ，从而在编码器端就主动识别出对分类决策至关重要的对象和区域。

其中 是空间退火系数。

第三阶段是局部上下文的非线性精炼。最后，经过通道和空间双重调制的特征 被送入TinyWindowMHSA模块。该模块通过高效的窗口化多头自注意力（Windowed MHSA）机制，对特征图进行局部的非线性上下文精炼，捕捉标准卷积难以建模的局部依赖关系，计算出一个特征残差 并加性地作用于 ，得到最终的

TQ-SAM的精髓在于其自适应退火（Adaptive Annealing）机制。上述三个级联阶段的调制强度（）均是质量 的函数。我们的策略确保了在低码率（较小，信息瓶颈最严重）时，这些系数取值较大，TQ-SAM会进行强力度的语义增强；而在高码率（较大，信息冗余）时，系数趋近于0，TQ-SAM平滑地"退火"为一个近乎透明的恒等映射（Identity Mapping）。这种设计使TQ-SAM成为一个智能的、按需激活的协处理器，精准地将语义增强资源分配到最需要它们的地方。

LSSP机制

Figure 3. Detailed structure of the Task-Quality-Aware Semantic Attention Network (TQ-SAM).It features a three-stage cascade: (1) Global Channel Modulation for quality adaptation, (2) Multi-scale Spatial Attention for context focus, and (3) Tiny Window MHSA for local refinement.

内置多任务语义头（MSH）
传统的端到端优化往往受限于像素级重建损失对语义信息的"监督模糊"。为此，我们在 LSSP 中设计了 MSH (多任务语义头) 以构建一条"梯度短路" (Gradient Short-circuit)通路。如图4所示，MSH 直接锚定于增强后的潜变量 ，允许分类任务的交叉熵损失绕过复杂的解码器重建过程，直接对潜在特征的分布进行强监督。这种设计确保了即便在极低码率的量化噪声干扰下，特征空间的关键语义流形依然能够被精确保持。

eaa0ba5cca37a428ad262aab01fcbca8

Figure 4. Illustration of the Multitask Semantic Head (MSH).

基于Swin块的层次化高频修复网络 (HFR-Swin)
针对人类视觉任务中因感知优化导致的"纹理冲刷"与"高频截断"问题，传统的后处理方案通常试图在全图像空间内进行端到端的映射，但这种方式常常导致图像结构的过度平滑或产生伪影，难以恢复图像中的细节信息。为了解决这一问题，我们提出了HFR-Swin（层次化高频修复网络），该方法通过创新性地引入"显式高频闭环"（Explicit High-Frequency Closed-Loop）机制，在保持视觉保真度的同时精确恢复图像细节。

与标准的超分辨率网络不同，HFR-Swin并不依赖于传统的像素级细节恢复，而是在信号域工作，专注于通过恢复丢失的高频残差来补偿压缩过程中造成的细节损失。具体来说，我们将基线重建图像的拉普拉斯边缘图（Laplacian Edge Map）作为显式输入，这一设计迫使网络专注于预测图像中丢失的高频信息（）。通过结合高频闭环损失（High-Frequency Closed-loop Loss），HFR-Swin执行一种"受控重建"策略，利用Swin Transformer[18]的长程建模能力，从低频结构中推断并恢复丢失的高频纹理，且无需传输任何额外的比特。

HFR-Swin的架构采用了类似U-Net[28]的多尺度融合网络，但不同于传统的后处理模块，它引入了一个核心的"高频闭环"设计（见图5）。在这一设计中，输入不仅是基线重建图像，而是基线图像与其拉普拉斯高通滤波（）结果的和。通过在输入端显式注入边缘信息，网络能够在最初阶段便专注于高频结构的恢复。这一设计与我们的训练目标（低失真训练中的）完美契合，其中损失函数同样是定义在拉普拉斯高通域上的均方误差（MSE），从而构建了从输入到监督的"高频输入-高频监督"闭环。

在HFR-Swin的层次化结构中，核心创新体现在U-Net瓶颈层（图5中心的Swin Transformer Block）。我们创新性地使用了TinySwinBlock，替代了传统的CNN架构，以突破标准CNN局部感受野的限制，使其能够有效捕捉长程依赖，从而精准恢复复杂的纹理细节。此外，HFR-Swin通过编码路径、Swin瓶颈和解码路径（上采样）融合多尺度特征（见图5右侧），并采用一种内容感知的空间门控策略（Content-Aware Spatial Gating）来预测最终的高频残差。具体而言，通过空间注意力模块（Spatial Attention）分析融合后的特征（feat），生成一个空间掩码（attn），该掩码通过逐元素相乘的方式作用于特征图feat，实现了空间上的自适应调整。最终，经过空间门控处理的特征图用于预测高频残差图，这一残差经过缩放后加回基线图像，生成最终的高保真度重建图像（）。

HFR-swin

Figure 5. The architecture of the Hierarchical High-Frequency Restoration Network (HFR-Swin)

训练目标与优化
为实现"动态特化"框架，我们采用了与架构相匹配的两阶段优化策略。第一阶段（Stage-1）训练一个通用的、面向感知质量的主干网络。第二阶段（Stage-2），我们固定主干参数，并根据任务指令激活相应的协处理器，采用动态特化的优化目标（Dynamic Specialization Objectives）进行微调。

分类任务优化目标
针对机器视觉分类任务的优化目标 ，其核心在于解决存在的"语义鸿沟"问题，为此我们为优化目标 设计了一套多方面协同优化（Multi-faceted Co-optimization）策略。该策略旨在最小化基础率失真损失（）和感知损失（）的同时，引入一个复合的语义监督包（Composite Semantic Supervision Package），记为。总损失函数定义如下：

其中，是继承自MPA的路径比例损失。而我们的核心创新在于 ，它被设计用于解决MPA[17]中"间接像素监督"和"语义信息丢失"两大瓶颈。 由三个高度协同的组件构成：

首先，（双重交叉熵监督）是实现"直接梯度通路"的关键。我们同时在像素空间（通过外部教师模型(ConvNeXt-Tiny[25])对）和潜在空间（通过我们的MSH对）施加CE监督。 项构建了一个从任务损失到潜变量 的"梯度短路"，从而绕过了间接的像素重建过程。其次，（多层次知识蒸馏）[26，27]确保了压缩表示在语义上与原始图像 一致。它强制重建图像 在外部教师模型上的行为在多个层级上逼近 的行为，这包括在Logits层（，通过KL散度）和深度特征层（与 ）进行全面的特征空间对齐。最后，（门控-显著性空间对齐）强制解码器的内部路径门控在空间上对齐于一个由教师模型生成的混合显著图（），引导模型将宝贵的比特和计算资源空间地分配给对分类任务真正重要的区域。

低失真任务优化目标
针对人类视觉低失真任务，旨在解决标准端到端MSE损失所导致的"监督模糊"（Supervision-Blurring）问题。我们发现，仅靠在最终重建图像 上计算的标准率失真损失 ，难以引导HFR-Swin模块精准地学习"丢失的高频"。为此，我们设计了一个显式（Explicit）的高频残差监督策略[29，30]。总损失函数 被定义为标准率失真目标 与一个专用的高频残差损失 的加权和：

其中， 是在最终重建图像上计算的标准率失真损失（主要包含MSE和Bpp项）。我们的核心创新在于高频残差损失（）。我们使用一个固定的拉普拉斯高通滤波器 来显式地提取高频分量，并定义：

该损失显式地强制HFR-Swin模块（它负责从生成）所预测的高频残差（）必须与真实的高频残差（）相匹配。为确保这个基于Swin Transformer的模块稳定收敛，此专用损失还辅以渐进式训练策略和为其设置2倍学习率的优化方案。

Experiments
数据集与评估协议
**数据集 (Datasets):**我们所提出的HVM框架采用两阶段训练策略。第一阶段（Stage 1）泛化主干训练：我们使用一个由Flicker2W [35]、DIV2K [33]和CLIC [34]训练集构成的混合数据集（约23K张图像）来训练我们的基础编解码器主干。第二阶段（Stage 2）特定任务优化：(a) 我们的潜在空间语义引导（LSSP）机制专为机器视觉的分类任务而设计，因此在ImageNet-1K [31] 训练集上进行优化；(b) 我们的高频残差处理器（HFR）专为高保真（High-Fidelity）重建而设计，在与Stage 1相同的混合数据集上进行训练。评估（Evaluation）：我们使用标准基准进行评估。HV压缩性能（Distortion & Realism）在Kodak [32]和CLIC 测试集上进行评估。MV分类性能在ImageNet-1K验证集上进行评估。

**训练 (Training)：**我们的框架使用Adam [36]优化器进行端到端训练，基于CompressAI [40] PyTorch库实现,批处理大小（Batch size）设为8 ，初始学习率设为 ，并在最后25%的步数中衰减至 。第一阶段（General Backbone Training）：我们首先训练通用的编解码器主干3M步 ，以建立一个高质量的感知表示作为所有下游任务的共享基础。第二阶段（Task-Specific Co-Processor Optimization）：在冻结主干参数后，我们为特定任务优化我们所提出的协处理器，总步数为500K 。

**LSSP (分类任务) 机制优化：**此阶段的核心是训练LSSP机制（包括TQ-SAM 和 MSH）以及相关的动态路径参数。为实现我们所提出的"主动瓶颈端协同优化"范式，我们设计了一个复合损失函数，并使用一个预训练的ConvNeXt-Tiny 作为外部教师模型。该复合损失函数由多个协同的监督信号构成：它不仅包括在最终重建图像 上计算的外部交叉熵，还创新性地引入了在瓶颈端MSH上计算的、用于"梯度短路"的直接潜空间交叉熵。此外，为了实现深度语义对齐，该损失函数还整合了Logits知识蒸馏（kd_loss） 与 特征图蒸馏（feature_loss）。
**HFR-swin (高保真MSE) 机制优化：**此阶段的核心是训练HFR-swin模块的相关参数。为了实现精准的"损失-目标对齐"，我们引入了高频残差损失（）（如 3.4.2 节所定义）。该损失使用拉普拉斯高通滤波器，显式地监督HFR网络去拟合"真实高频"与"基线重建高频"之间的差值。为确保基于Swin Transformer的HFR模块稳定收敛，我们采用了渐进式训练和全局仿射调节，并为其设置了2倍的学习率。
**评估 (Evaluation)：**我们采用全面的评估协议来验证我们统一框架在HV和MV两个轴上的性能。人类视觉 (HV) 评估：我们使用PSNR（峰值信噪比）来衡量失真（distortion），并使用LPIPS[37] 来衡量感知真实感（realism）。机器视觉 (MV) 评估：我们所提出的LSSP机制的性能通过Top-1准确率 在ImageNet验证集上进行评估。评估时，图像首先被缩放至短边292像素，然后中心裁剪为 。

与SOTA方法的比较
为了全面评估我们所提出的"动态特化"框架（记为 "Ours"）的有效性，我们将其与一系列代表性的最先进（SOTA）图像编码模型进行了定量比较。如图6所示，对比涵盖了面向机器视觉的图像分类任务，以及面向人类视觉的低失真（PSNR）和感知（LPIPS）任务。对比模型包括同类统一模型 (如基准 MPA [17], MRIC [11], CRDR [12])、感知优化锚点 (HiFiC [38])、基础学习编码器 (TinyLIC [39])、任务特定优化模型 ( TransTIC [5])。

论文数据图

Figure 6. Rate-Distortion and Rate-Accuracy performance comparison with SOTA methods.Top row: PSNR (Distortion) on Kodak and DIV2K datasets, and Top-1 Accuracy on ImageNet-1K. Bottom row: LPIPS (Perceptual Quality) on Kodak and DIV2K.

**对于机器视觉，**我们旨在评估LSSP协处理器在信息瓶颈严重时，保持语义保真度的能力。如图6（右）所示，我们的方法（红色星形曲线, "Ours (Full Cls.)"）在极具挑战性的低码率区域（< 0.4 bpp）建立了新的SOTA性能。在约0.15 bpp的极低码率下，我们的模型达到了77.92%的Top-1准确率，相较于"静态妥协"的基准MPA[16]（紫色曲线）实现了约1.7%的增益，并全面超越了TransTIC (VPT)等专用模型。这一"低码率优势"是LSSP机制有效性的直接证明。基准MPA的"静态"潜变量 在低码率下遭遇了严重的语义信息破坏；而我们的LSSP机制通过TQ-SAM模块在解码器侧的语义增强、以及MSH和 所构建的直接梯度通路，实现了卓越的"语义编码效率"，确保了模型在码流极度受限时，依然能优先保留对分类任务至关重要的判别性特征。

Table 1. Quantitative comparison of Top-1 Accuracy (%) on ImageNet-1K dataset.

| Method | Dataset：ImageNet-1K | | | | | | | | | | | --- | --- | | | | | | | | | | --- | --- | --- | --- | --- | --- | --- | --- | --- | | q=1 | | q=2 | | q=3 | | q=4 | | q=5 | | | BPP | Top 1 acc(%) | BPP | Top 1 acc(%) | BPP | Top 1 acc(%) | BPP | Top 1 acc(%) | BPP | Top 1 acc(%) | | VTM17.1 | 0.241 | 65.112 | 0.339 | 69.264 | 0.624 | 75.471 | 1.015 | 78.862 | 1.793 | 79.986 | | TransTIC(VPT) | 0.121 | 65.374 | 0.189 | 72.615 | 0.321 | 75.173 | 0.5135 | 77.688 | | | | MPA(Full Cls) | 0.152 | 76.23 | 0.232 | 78.362 | 0.341 | 79.964 | 0.486 | 80.45 | 0.663 | 81.12 | | Ours(Perc.) | 0.152 | 75.96 | 0.226 | 78.112 | 0.331 | 79.87 | 0.478 | 80.03 | 0.671 | 80.38 | | Ours(MSE) | 0.106 | 56.830 | 0.160 | 64.256 | 0.239 | 70.389 | 0.358 | 74.225 | 0.731 | 77.124 | | Ours(Cls.) | 0.164 | 77.92 | 0.242 | 79.36 | 0.359 | 80.22 | 0.522 | 80.93 | 0.502 | 81.49 |

对于人类视觉，我们的框架展示了其解耦"感知-失真"（P-D）冲突的能力。如图6（左，Kodak）所示，MPA[16]（紫色曲线）被"锁定"（locked-in）在一个"静态妥协"的帕累托点上：它在感知（LPIPS）上表现尚可，但在失真（PSNR）上性能不佳（"Baseline (Full MSE.)"），其轻量级路径无法克服Stage-1感知主干对高频信号的抑制。相比之下，我们的"动态特化"框架并未被锁定。当接收条件激活指令时，HFR-Swin协处理器被激活，模型动态地将计算图重配至"信号保真度"最优状态。如图6（左）所示，我们的 "Ours (Full MSE.)" （红色方形曲线）相较于基准MPA的对应路径（紫色方形曲线）取得了巨大的性能飞跃，在0.2 bpp的低码率点实现了达到了1.1 dB的PSNR增益，成功解决了基准模型在低失真任务上的短板。

图6（中，LPIPS）"Ours (Full Perc.)"的实验结果进一步验证了 HFR-Swin 模块在架构设计上的优越性与鲁棒性。尽管引入HFR-Swin的初衷是针对信号保真度的强化，但实验显示，但我们的感知性能曲线（橙色）相对于基准（紫色）仅产生了可忽略的边际偏差（LPIPS波动 < 0.01）。这一优异的'感知保持'特性源于HFR-Swin 模块精妙的"非侵入式"残差架构设计，它并非对由感知主干生成的基线图像进行破坏性的重构，而是利用 Swin Transformer 强大的非局部上下文建模能力，以"结构化补全（Structured Completion）"的方式，精准且连贯地恢复丢失的高频纹理。这种设计确保了模型在大幅提升信号保真度（见左图 PSNR 增益）的同时，能够严格保全原始的感知语义分布。

Table 2. Rate-Distortion performance comparison on Kodak dataset.

| Method | Dataset：Kodak | | | | | | | | | | | | --- | --- | | | | | | | | | | | --- | --- | --- | --- | --- | --- | --- | --- | --- | | q=1 | | q=2 | | q=3 | | q=4 | | q=5 | | | | BPP | PSNR | BPP | PSNR | BPP | PSNR | BPP | PSNR | BPP | PSNR | | HiFiC | 0.176 | 27.731 | 0.351 | 29.608 | 0.535 | 31.780 | | | | | | | MRIC | 0.097 | 28.121 | 0.152 | 29.178 | 0.255 | 30.980 | 0.381 | 32.644 | 0.560 | 34.364 | | | CRDR | 0.127 | 27.992 | 0.172 | 29.415 | 0.262 | 30.972 | 0.397 | 32.358 | 0.558 | 34.582 | | | TransLIC | 0.096 | 28.031 | 0.151 | 29.388 | 0.225 | 30.560 | 0.341 | 32.204 | 0.511 | 34.074 | | | MPA(Full MSE) | 0.114 | 28.112 | 0.182 | 29.415 | 0.259 | 30.952 | 0.369 | 32.381 | 0.548 | 34.182 | | | Ours(Full MSE) | 0.107 | 29.213 | 0.165 | 29.982 | 0.265 | 31.421 | 0.352 | 32.612 | 0.502 | 34.096 | |

综上所述，我们的框架是"统一模型"范式的一次重大演进。它摒弃了"静态妥协"，实现了"动态特化"。通过再解码器侧通过条件激活在MV（LSSP）和HV（HFR-Swin）的协处理器之间进行架构切换。我们的实验（附件图）证明，这种"动态特化"策略在低码率范围内，超越了"静态妥协"的基准模型。

消融实验（Ablation Study）
为了定量地解耦并验证我们"动态特化"框架中各个组件的独立贡献如 LSSP 框架、HFR-Swin 模块以及关键优化策略，我们设计了两组消融实验 。我们分别在分类任务和低失真任务上对这两个协处理器进行独立的性能剥离分析。

LSSP机制对机器视觉性能的消融分析
在表1中，我们旨在定量地证实我们的LSSP核心论点：即卓越的机器视觉性能源于"解码器侧的语义增强（TQ-SAM）"与"直接梯度通路（MSH + ）"的协同作用。模型(a)为基准MPA[16]（即"静态妥协"模型），其Top-1准确率在0.152 bpp时为76.23%。模型(b)首先验证了"解码器侧语义增强"的独立价值。通过在模型(a)上仅集成TQ-SAM模块，模型在BD-Acc上即获得了0.62%的提升，并在BD-Rate上取得了-21.36%的显著节省。这强有力地证明了TQ-SAM的质量感知注意力和空间注意力是有效的，它通过在解码器侧对潜变量 进行主动的语义重塑，极大地提升了"语义编码效率"。模型(c)（我们的完整LSSP方案）则证明了"协同作用"的必要性。在模型(b)的基础上，我们进一步集成了MSH模块及配套的 优化策略（3.4.1节）。性能随即产生增益：BD-Acc提升至+1.04%，BD-Rate节省深化至-35.23%，并且在最关键的低码率点，Top-1准确率提升了+1.69%。这有效的证明了MSH作为**"梯度枢纽"**的价值：它成功地将外部教师的强大监督信号（如多层次知识蒸馏）直接反向传播至TQ-SAM模块，使其潜变量增强与分类任务的目标完美对齐，彻底解决了"间接像素监督"的瓶颈。

Table 3. Ablation study of the LSSP mechanism on ImageNet-1K.

Modules	TQ-SAM	MSH(+adv.Losses)	BD-Acc↑(bpp:0.13-0.5)	Top-1 Acc @ q=1(≈0.15bpp)	Top-1 (vs. a)	BD-Rate↓(bpp:0.13-0.5)
(a) Baseline			(Reference)	76.23% (at 0.152 bpp)	(Reference)	(Reference)
(b) + TQ-SAM	√		+0.62 %	77.29% (at 0.164 bpp)	+1.06 %	-21.36%
(c) Ours(LSSP)	√	√	+1.04 %	77.92% (at 0.164 bpp)	+1.69 %	-35.23%
(注：(MSH)中的 Adv. Losses 指3.4节中的多层次知识蒸馏 和 损失)

HFR-swin模块对人类视觉低失真性能的消融分析
我们旨在证实我们的HFR-Swin核心论点，即信号保真度（PSNR）的增长源于"非局部架构（Swin）"与"精准监督（）"的协同作用。模型(a)为基准MPA[16]的低失真路径，其PSNR性能受限于Stage-1的感知优化主干。模型(b)用于证伪一个简单假设。我们为模型(a)附加了一个简单的CNN后处理器，其BD-Rate节省微乎其微（Kodak上仅-0.97%）。这证明了基准模型的高频损失本质上不是一个"局部"问题，无法通过常规的局部滤波来解决。

模型(c)用于验证"非局部架构"的必要性。我们将CNN瓶颈替换为我们的HFR-Swin瓶颈（但不使用 监督）。性能立即获得了提升（Kodak上BD-Rate节省达-5.89%）。这证明了Swin Transformer的非局部建模能力是恢复在感知优化中被破坏的"结构性高频"所必需的正确架构选择。模型(d)（我们的完整HFR方案）最终证明了"协同作用"的价值。在强大的Swin架构基础上，我们进一步引入了专用的高频残差监督 （3.4.2节）。性能再次得到了提升（Kodak上BD-Rate节省至-12.68%），在0.1bpp的低码率点实现了约+1.1 dB的PSNR增益。这证明了，一个强大的非局部架构（Swin）必须与一个精准的、域匹配的监督信号（）相结合，才能解决端到端MSE损失在细节恢复上的"监督模糊"问题，从而实现性能最大化。

Table 4. Ablation study of the HFR-Swin module on Kodak dataset.

#	模型配置测试数据集Kodak	PSNR @ q=1(≈0.1bpp)	PSNR@ (vs. a)↑	BD-Rate↓(bpp:0.1-0.5)
(a)	Baseline(Full MSE.)	28.11 (at 0.114 bpp)	(Reference)	(Reference)
(b)	(a) + HFR (Simple CNN)	28.17 (at 0.103 bpp)	+0.06	-0.9658 %
(c)	(a) + HFR-Swin (w/o )	28.82 (at 0.108 bpp)	+0.71	-5.8932 %
(d)	Ours (Full MSE.)	29.21 (at 0.107 bpp)	+1.10	-12.6772 %
Table 5. Ablation study of the HFR-Swin module on DIV2K dataset.

#	模型配置测试数据集DIV2K	PSNR @ q=1(≈0.1bpp)	PSNR@ (vs. a)↑	BD-Rate↓(bpp:0.1-0.5)
(a)	Baseline(Full MSE.)	28.69 (at 0.114 bpp)	(Reference)	(Reference)
(b)	(a) + HFR (Simple CNN)	28.86 (at 0.105 bpp)	+0.17	-1.0236 %
(c)	(a) + HFR-Swin (w/o )	29.17 (at 0.114 bpp)	+0.48	-4.8654 %
(d)	Ours (Full MSE.)	29.86 (at 0.109 bpp)	+1.15	-11.3471 %
综上所述，我们的"动态特化"框架的成功并非偶然。在MV端，LSSP的性能源于"潜变量增强（TQ-SAM）"与"直接梯度通路（MSH）"的协同；在HV端，HFR-Swin的性能源于"非局部架构（Swin）"与"显式残差监督（）"的协同。每一项创新设计都被证明是不可或缺的。

结论
本文针对当前人机协同视觉编码（HVC）中普遍存在的"静态妥协"瓶颈，提出了一种基于范式转换的"动态特化"框架。不同于传统方法在单一静态特征空间内平衡冲突的任务需求，我们从架构设计层面提出了双域解耦（Dual-Domain Decoupling）策略。具体来说，通过引入按需激活的协处理器，我们在特征域中通过"梯度短路"机制主动调整语义流形，在信号域中则通过"显式闭环"机制生成高频纹理。实验结果表明，基于这种"通用主干与任务特化适配"设计，在极低码率区间取得了显著增益，成功突破了传统统一模型在语义准确度与信号保真度之间的折衷限制。本工作不仅提供了一个高效的编码框架，也验证了一个关键观点，物理层面的运算域分离是解决多目标优化冲突的有效路径。未来，我们将进一步探索细粒度的动态调度机制（如基于内容的块级自适应激活），并计划将这一双域特化范式推广到视频编码及其他多模态理解任务中，以推动构建真正通用的智能视觉基础设施。

参考文献：

Duan L, Liu J, Yang W, et al. Video coding for machines: A paradigm of collaborative compression and intelligent analytics[J]. IEEE Transactions on Image Processing, 2020, 29: 8680-8695.
Le N, Zhang H, Cricri F, et al. Image coding for machines: an end-to-end learned approach[C]//ICASSP 2021-2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2021: 1590-1594.
Chamain L D, Racapé F, Bégaint J, et al. End-to-end optimized image compression for machines, a study[C]//2021 Data Compression Conference (DCC). IEEE, 2021: 163-172.
[4] Song M, Choi J, Han B. Variable-rate deep image compression through spatially-adaptive feature transform[C]//Proceedings of the IEEE/CVF international conference on computer vision. 2021: 2380-2389.

[5] Chen Y H, Weng Y C, Kao C H, et al. Transtic: Transferring transformer-based image compression from human perception to machine perception[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2023: 23297-23307.

[6] Hu Y, Yang S, Yang W, et al. Towards coding for human and machine vision: A scalable image coding approach[J]. arXiv preprint arXiv:2001.02915, 2020.

[7] Choi H, Bajić I V. Scalable image coding for humans and machines[J]. IEEE Transactions on Image Processing, 2022, 31: 2739-2754.

[8] Feng R, Jin X, Guo Z, et al. Image coding for machines with omnipotent feature learning[C]//European Conference on Computer Vision. Cham: Springer Nature Switzerland, 2022: 510-528.

[9] Duan Z, Ma Z, Zhu F. Unified architecture adaptation for compressed domain semantic inference[J]. IEEE Transactions on Circuits and Systems for Video Technology, 2023, 33(8): 4108-4121.

[10] Li H, Zhang X. Human-machine collaborative image compression method based on implicit neural representations[J]. IEEE Journal on Emerging and Selected Topics in Circuits and Systems, 2024, 14(2): 198-208.

[11] Agustsson E, Minnen D, Toderici G, et al. Multi-realism image compression with a conditional generator[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 22324-22333.

[12] Iwai S, Miyazaki T, Omachi S. Controlling rate, distortion, and realism: Towards a single comprehensive neural image compression model[C]//Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision. 2024: 2900-2909.

[13] Ghouse N F, Petersen J, Wiggers A, et al. A residual diffusion model for high perceptual quality codec augmentation[J]. arXiv preprint arXiv:2301.05489, 2023.

[14] Körber N, Kromer E, Siebert A, et al. Egic: enhanced low-bit-rate generative image compression guided by semantic segmentation[C]//European Conference on Computer Vision. Cham: Springer Nature Switzerland, 2024: 202-220.

[15] Sener O, Koltun V. Multi-task learning as multi-objective optimization[J]. Advances in neural information processing systems, 2018, 31.

[16] Gao C, Liu D, Li L, et al. Towards task-generic image compression: A study of semantics-oriented metrics[J]. IEEE Transactions on Multimedia, 2021, 25: 721-735.

[17] Zhang X, Guo P, Lu M, et al. All-in-one image coding for joint human-machine vision with multi-path aggregation[J]. Advances in Neural Information Processing Systems, 2024, 37: 71465-71503.

[18] Liu Z, Lin Y, Cao Y, et al. Swin transformer: Hierarchical vision transformer using shifted windows[C]//Proceedings of the IEEE/CVF international conference on computer vision. 2021: 10012-10022.

[19] Zou R, Song C, Zhang Z. The devil is in the details: Window-based attention for image compression[C]//Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 2022: 17492-17501.

[20] Qian Y, Lin M, Sun X, et al. Entroformer: A transformer-based entropy model for learned image compression[J]. arXiv preprint arXiv:2202.05492, 2022.

[21] Hu J, Shen L, Sun G. Squeeze-and-excitation networks[C]//Proceedings of the IEEE conference on computer vision and pattern recognition. 2018: 7132-7141.

[22] Woo S, Park J, Lee J Y, et al. Cbam: Convolutional block attention module[C]//Proceedings of the European conference on computer vision (ECCV). 2018: 3-19.

[23] Perez E, Strub F, De Vries H, et al. Film: Visual reasoning with a general conditioning layer[C]//Proceedings of the AAAI conference on artificial intelligence. 2018, 32(1).

[24] Chollet F. Xception: Deep learning with depthwise separable convolutions[C]//Proceedings of the IEEE conference on computer vision and pattern recognition. 2017: 1251-1258.

[25] Liu Z, Mao H, Wu C Y, et al. A convnet for the 2020s[C]//Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. 2022: 11976-11986.

[26] Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network[J]. arXiv preprint arXiv:1503.02531, 2015.

[27] Yang Z, Li Z, Shao M, et al. Masked generative distillation[C]//European conference on computer vision. Cham: Springer Nature Switzerland, 2022: 53-69.

[28] Ronneberger O, Fischer P, Brox T. U-net: Convolutional networks for biomedical image segmentation[C]//International Conference on Medical image computing and computer-assisted intervention. Cham: Springer international publishing, 2015: 234-241.

[29] Rahaman N, Baratin A, Arpit D, et al. On the spectral bias of neural networks[C]//International conference on machine learning. PMLR, 2019: 5301-5310.

[30] Liu L, Liu J, Yuan S, et al. Wavelet-based dual-branch network for image demoiréing[C]//European conference on computer vision. Cham: Springer International Publishing, 2020: 86-102.

[31] Deng J, Dong W, Socher R, et al. Imagenet: A large-scale hierarchical image database[C]//2009 IEEE conference on computer vision and pattern recognition. Ieee, 2009: 248-255.

[32] Kodak E. Kodak lossless true color image suite (photocd pcd0992)[J]. URL http://r0k. us/graphics/kodak, 1993, 6(2): 5.

[33] Agustsson E, Timofte R. Ntire 2017 challenge on single image super-resolution: Dataset and study[C]//Proceedings of the IEEE conference on computer vision and pattern recognition workshops. 2017: 126-135.

[34] George T, Wenzhe S, Radu T, et al. Workshop and challenge on learned image compression (clic)[J]. 2018.

[35] Plummer B A, Wang L, Cervantes C M, et al. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models[C]//Proceedings of the IEEE international conference on computer vision. 2015: 2641-2649.

[36] Kingma D P. Adam: A method for stochastic optimization[J]. arXiv preprint arXiv:1412.6980, 2014.

[37] Zhang R, Isola P, Efros A A, et al. The unreasonable effectiveness of deep features as a perceptual metric[C]//Proceedings of the IEEE conference on computer vision and pattern recognition. 2018: 586-595.

[38] Mentzer F, Toderici G D, Tschannen M, et al. High-fidelity generative image compression[J]. Advances in neural information processing systems, 2020, 33: 11913-11924.

[39] Ming Lu, Fangdong Chen, Shiliang Pu, and Zhan Ma. High-efficiency lossy image coding through adaptive neighborhood information aggregation. arXiv preprint arXiv:2204.11448, 2022.

[40] Bégaint J, Racapé F, Feltman S, et al. Compressai: a pytorch library and evaluation platform for end-to-end compression research[J]. arXiv preprint arXiv:2011.03029, 2020.

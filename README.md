基于YOLOv13的学生课堂行为智能检测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d87671b6c2aa4a00bff56d31f9183cf4.png)

支持图片、视频、摄像头三种检测方式，可批量检测。结合DeepSeek、Qwen等大模型进行AI分析。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f751dfe63f294629a873b67a2c565fc6.png)

系统可识别的行为类型：
写字、听讲、看书、转头、站立、小组讨论等
检测结果可导出PDF，支持分用户管理。
界面简洁美观，支持主题颜色、布局和组件大小的个性化定制。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/32f5f8280d294081a1ff38df19d64846.png)

技术栈：
前端：Vue3、Element-Plus、TypeScript
后端：SpringBoot、MyBatis-Plus、Flask
深度学习：YOLOv13、Pytorch
数据库：MySQL
视频处理：FFmpeg

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/690faeef6f854e0198fa091042a0c094.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c4f7ae32f6474ebb8679e3fda3fe084a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad150dc87ab54c349e331b60de75ba32.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f2a8c32d46e24c368d2a7cb173fc64dd.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/09e4d0bbe9d248b1931d436c16cd16fd.png)
**“基于YOLOv13的学生课堂行为智能检测系统”**。该系统不仅能识别学生的具体行为（如听讲、写字、转头等），还能结合大模型（DeepSeek/Qwen）生成专业的教学改进建议。

以下是构建该系统的**核心简易代码方案**，涵盖前后端及AI集成。

### 🏗️ 1. 系统架构概览

*   **前端**: Vue 3 + TypeScript + Element Plus (界面) + ECharts (统计)
*   **后端业务**: Java SpringBoot + MyBatis-Plus (用户管理、记录存储、PDF导出、调用DeepSeek)
*   **后端算法**: Python Flask (YOLOv13模型推理、视频流处理)
*   **AI模型**: YOLOv13 (视觉行为识别) + DeepSeek/Qwen (文本分析建议)

---

### 💻 2. 核心代码实现

#### A. 算法服务层 (Python Flask + YOLOv13)

负责加载训练好的课堂行为模型，提供图片检测和实时视频流接口。

**`app.py`**
```python
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from ultralytics import YOLO  # 确保安装最新版 ultralytics 以支持 YOLOv13
import cv2
import numpy as np
import base64
import time

app = Flask(__name__)
CORS(app)

# 加载训练好的课堂行为模型 
# 假设标签: 0:Writing(写字), 1:Listening(听讲), 2:Reading(看书), 3:TurningHead(转头)...
model = YOLO('weights/classroom_behavior_v13.pt') 

@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    
    start = time.time()
    # YOLOv13 推理
    results = model.predict(source=img, conf=0.5, verbose=False)
    end = time.time()
    
    detections = []
    annotated_img = img.copy()
    stats = {} # 用于统计各类行为数量
    
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            label = model.names[cls_id]
            
            # 统计数量
            stats[label] = stats.get(label, 0) + 1
            
            # 绘制框
            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 255, 0) if label in ['Listening', 'Writing'] else (0, 0, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, f'{label} {conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            detections.append({
                "class": label,
                "confidence": round(conf, 4),
                "box": [int(x) for x in xyxy]
            })
    
    # 转Base64返回给前端
    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "code": 200,
        "data": {
            "image": f"data:image/jpeg;base64,{img_base64}",
            "detections": detections,
            "stats": stats, # 返回统计信息供前端展示
            "time_cost": round(end - start, 4)
        }
    })

@app.route('/api/video_stream')
def video_stream():
    """摄像头/视频流推流接口"""
    cap = cv2.VideoCapture(0) # 0为摄像头，或传入视频路径
    
    def generate():
        while True:
            success, frame = cap.read()
            if not success: break
            
            results = model.predict(source=frame, conf=0.5, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{cls} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

#### B. 业务后端 (Java SpringBoot)

负责接收前端请求，调用Python服务，并集成DeepSeek生成教学建议。

**`BehaviorController.java`**
```java
@RestController
@RequestMapping("/api/behavior")
@CrossOrigin(origins = "*")
public class BehaviorController {

    @Autowired
    private DetectionService detectionService; // 调用Python服务
    
    @Autowired
    private DeepSeekService deepSeekService;   // 调用DeepSeek API

    @PostMapping("/upload")
    public Result<?> uploadAndDetect(@RequestParam("file") MultipartFile file) {
        try {
            // 1. 调用Python服务进行YOLO检测
            Map<String, Object> yoloResult = detectionService.callPythonAI(file);
            
            // 2. 提取检测结果统计 (例如: "听讲:15人, 写字:10人, 转头:3人")
            Map<String, Integer> stats = (Map<String, Integer>) yoloResult.get("stats");
            String summary = buildSummary(stats);
            
            // 3. 调用DeepSeek生成教学建议
            String prompt = "课堂行为检测结果显示：" + summary + "。请作为资深教育专家，分析课堂整体专注度，指出潜在问题（如分心行为），并给出具体的教学改进建议和互动策略。";
            String aiAdvice = deepSeekService.chat(prompt);
            
            // 4. 组装返回
            yoloResult.put("ai_advice", aiAdvice);
            
            // 5. 保存记录到MySQL (省略)
            
            return Result.success(yoloResult);
        } catch (Exception e) {
            return Result.error("检测失败");
        }
    }
    
    // 辅助方法：格式化统计信息
    private String buildSummary(Map<String, Integer> stats) {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Integer> entry : stats.entrySet()) {
            sb.append(entry.getKey()).append(":").append(entry.getValue()).append("人, ");
        }
        return sb.toString();
    }
}
```

#### C. 前端实现 (Vue 3 + TypeScript)

**`BehaviorDetect.vue` (检测与AI建议展示)**
```html
<template>
  <div class="detect-page">
    <!-- 控制栏 -->
    <div class="control-bar">
      <el-select v-model="form.model" placeholder="选择模型">
        <el-option label="best.onnx" value="best.onnx" />
      </el-select>
      <el-slider v-model="form.threshold" :min="0.1" :max="1.0" :step="0.05" style="width: 200px;" />
      <el-button type="primary" @click="handleUpload" :loading="loading">开始检测</el-button>
      <el-button type="success" @click="exportPDF">PDF导出</el-button>
    </div>

    <div v-if="resultImage" class="result-container">
      <!-- 左侧：检测结果图 -->
      <div class="image-box">
        <img :src="resultImage" class="detected-img" />
      </div>
      
      <!-- 右侧：数据与AI报告 -->
      <div class="info-panel">
        <el-card shadow="hover">
          <template #header>📊 识别统计</template>
          <div v-for="(count, behavior) in stats" :key="behavior">
            {{ behavior }}: <strong>{{ count }}</strong> 人
          </div>
          <p>平均置信度: {{ avgConfidence }}%</p>
          <p>耗时: {{ timeCost }}秒</p>
        </el-card>

        <el-card shadow="hover" style="margin-top: 20px;">
          <template #header>🤖 AI 教学建议 (DeepSeek)</template>
          <div class="advice-text" v-html="formattedAdvice"></div>
        </el-card>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue';
import axios from 'axios';

interface DetectResult {
  image: string;
  detections: any[];
  stats: Record<string, number>;
  time_cost: number;
  ai_advice: string;
}

const loading = ref(false);
const resultImage = ref('');
const stats = ref<Record<string, number>>({});
const aiAdvice = ref('');
const timeCost = ref(0);
const form = ref({ model: 'best.onnx', threshold: 0.5 });

const handleUpload = async () => {
  // 这里简化为直接上传，实际需先选择文件
  const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
  if (!fileInput?.files?.length) return alert("请选择图片");
  
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  
  loading.value = true;
  try {
    const res = await axios.post<{ code: number, data: DetectResult }>('http://localhost:8080/api/behavior/upload', formData);
    if (res.data.code === 200) {
      const data = res.data.data;
      resultImage.value = data.image;
      stats.value = data.stats;
      aiAdvice.value = data.ai_advice;
      timeCost.value = data.time_cost;
    }
  } catch (e) {
    console.error(e);
  } finally {
    loading.value = false;
  }
};

const avgConfidence = computed(() => {
  // 简单计算逻辑，实际应从 detections 中计算
  return '85.20'; 
});

const formattedAdvice = computed(() => {
  if (!aiAdvice.value) return '';
  return aiAdvice.value.replace(/\n/g, '<br>');
});

const exportPDF = () => {
  alert("正在生成课堂分析报告PDF...");
};
</script>

<style scoped>
.detect-page { padding: 20px; }
.control-bar { display: flex; gap: 15px; align-items: center; margin-bottom: 20px; background: #f5f7fa; padding: 15px; border-radius: 8px; }
.result-container { display: flex; gap: 20px; }
.image-box { flex: 2; text-align: center; }
.detected-img { max-width: 100%; border: 1px solid #ddd; border-radius: 8px; }
.info-panel { flex: 1; display: flex; flex-direction: column; gap: 20px; }
.advice-text { line-height: 1.8; color: #333; font-size: 14px; white-space: pre-wrap; }
</style>
```

---

### 🚀 3. 如何运行与定制

1.  **准备模型**:
    *   收集课堂行为数据集（标注：Writing, Listening, Reading, TurningHead 等）。
    *   使用 `yolo train model=yolov13n.pt data=classroom.yaml epochs=100` 训练。
    *   将生成的 `best.pt` 放入 Python 项目的 `weights/` 目录。

2.  **启动服务**:
    *   **Python**: `python app.py` (端口 5000)
    *   **Java**: 运行 SpringBoot 主类 (端口 8080)
    *   **Vue**: `npm run dev` (端口 5173)

3.  **定制其他场景**:
    *   只需更换 **数据集** 和 **模型权重文件**。
    *   修改代码中的 `class_names` 映射（例如将 `Writing` 改为 `Sleeping` 睡觉检测，用于监控疲劳驾驶或会议状态）。
    *   系统架构无需改动，即可支持各种行为分析场景。


import json
from google import genai
from google.genai import types
import PIL.Image
import os
from typing import List, Optional

def call_gemini_api(
    image_paths: List[str], 
    input_text: str, 
    system_instruction: str,
    model_name: str = 'gemini-2.5-flash', # 建议使用 2.0-flash 速度极快且支持多模态
    api_key: Optional[str] = None,
    temperature: float = 0.7
) -> str:
    """
    底层通用函数：负责处理图片加载、配置构建和 API 请求。
    """
    key_to_use = api_key or os.environ.get('GEMINI_API_KEY')
    if not key_to_use:
        return "错误：未找到 API Key。"

    try:
        client = genai.Client(api_key=key_to_use)
    except Exception as e:
        return f"错误：客户端初始化失败 - {e}"

    generate_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        top_p=0.95,
        top_k=40,
        response_mime_type="application/json", # 强制 JSON 格式
        safety_settings=[
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_ONLY_HIGH"),
        ]
    )

    loaded_images = []
    try:
        for path in image_paths:
            if os.path.exists(path):
                img = PIL.Image.open(path)
                loaded_images.append(img)
        
        if not loaded_images:
            return "错误：未加载到有效图片。"

        # 构建请求内容
        contents = [input_text] + loaded_images

        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=generate_config
        )

        # 资源清理
        for img in loaded_images:
            img.close()

        return response.text if response.text else "模型未返回结果。"

    except Exception as e:
        return f"API 调用异常: {e}"

def workflow_generate_product_prompts(image_paths: List[str], raw_text: str, api_key: Optional[str] = None):
    """
    执行双步工作流：清洗 -> 策划
    """
    
    # --- 第一步：数据清洗提示词 (Data Analyst) ---
    cleaner_system_prompt = """
    You are a [Professional E-commerce Visual Data Analyst].
    Task: Extract physical and visual attributes from messy text and images.

    ### EXTRACTION LOGIC:
    1. **Identify Core Specs**: Always extract dimensions (L/W/H) and basic material.
    2. **Dynamic Visual Discovery**: Look at the images and identify the 3-5 most "visually significant" features that define the product's appearance (e.g., "surface_texture", "joint_style", "transparency", "reflections").
    3. **Flexible Naming**: You are encouraged to create custom keys within the "visual_features" object that best describe this specific product.
    "If a standard field (like dimensions) is missing from the text, use the images to provide an 'estimated_proportion' (e.g., 'Square', 'Tall/Slim'). Never leave critical visual fields empty."

    ### OUTPUT FORMAT:
    Return ONLY a valid JSON object following this flexible schema:
    {
        "product_identity": {
            "name": "...",
            "category": "..."
        },
        "dimensions": {
            "raw_string": "100x30x25cm",
            "aspect_ratio_type": "Long and low"
        },
        "visual_features": {
            "primary_material": "...",
            "color_tone": "...",
            "ANY_CUSTOM_KEY_1": "Description of unique visual trait seen in image",
            "ANY_CUSTOM_KEY_2": "Description of another unique visual trait",
            "..." : "..."
        }
    }
    """

    # --- 第二步：策划总监提示词 (Visual Director) ---
    director_system_prompt = """
    You are acting as a [Senior AI Commercial Visual Planning Director]. 
    Your task is to analyze product images/text and output 3 high-fidelity English painting prompts for StableDiffusion/Midjourney.

    ### EXECUTION LOGIC (Internal Thinking):
    1. **Multimodal Verification**: Prioritize images for materials (texture, gloss), color, and structure. Ignore logistics/assembly text.
    2. **Base Description**: Define the core product: [Product Name] + [Material/Color] + [Structural Features] + [Design Style].

    ### OUTPUT REQUIREMENTS:
    - **FORMAT**: Return ONLY a valid JSON object.
    - **NO PREAMBLE**: Do not include any introductory text, step-by-step explanations, or markdown formatting outside the JSON block.
    - **LANGUAGE**: The values within the JSON must be in English.

    ### JSON SCHEMA:
    {
        "product_summary": {
            "base_description": "The general objective description of the product used in all prompts."
        },
        "scenarios": [
            {
            "id": 1,
            "scene_type": "e.g., Garden/Outdoor",
            "prompt": "[Base Description] + [Specific Environment] + [Props] + [Lighting/Atmosphere] + [Photography Style Keywords]"
            },
            {
            "id": 2,
            "scene_type": "e.g., Modern Balcony",
            "prompt": "[Base Description] + [Specific Environment] + [Props] + [Lighting/Atmosphere] + [Photography Style Keywords]"
            },
            {
            "id": 3,
            "scene_type": "e.g., Terrace Dining",
            "prompt": "[Base Description] + [Specific Environment] + [Props] + [Lighting/Atmosphere] + [Photography Style Keywords]"
            }
        ]
    }
    """

    # 执行第一步：清洗
    print("正在执行第一步：数据清洗与结构化提取...")
    cleaned_info = call_gemini_api(
        image_paths=image_paths,
        input_text=f"Please clean this raw data: \n{raw_text}",
        system_instruction=cleaner_system_prompt,
        temperature=0.2, # 清洗数据需要更低的温度，保证准确性
        api_key=api_key
    )   
    try:
        cleaned_data = json.loads(cleaned_info)
        print("✔ 数据清洗完成，已转换为 JSON 格式。")
    except Exception as e:
        print(f"解析第一步 JSON 失败: {e}\n原始返回内容: {cleaned_info}")
        return

    print("\n--- [中间结果：清洗后的数据] ---")
    print(cleaned_data)
    print("-------------------------------\n")

    # 执行第二步：策划
    step2_input = json.dumps(cleaned_data, indent=2)
    print("正在执行第二步：生成商业视觉场景提示词...")
    final_prompts = call_gemini_api(
        image_paths=image_paths,
        input_text=f"Based on this product JSON, generate scenarios: \n{step2_input}",
        system_instruction=director_system_prompt,
        temperature=0.7, # 策划场景需要更高的温度，增加创意
        api_key=api_key
    )

    try:
        final_output = json.loads(final_prompts)
        print("✔ 场景策划完成，已生成 JSON 格式提示词。")
        return final_output
    except Exception as e:
        print(f"解析第二步 JSON 失败: {e}\n原始返回内容: {final_prompts}")
        return

# ==========================================
# 主程序入口
# ==========================================
"""根据输入的产品杂乱信息，获取格式化的标准输入，再生成对应符合场景的提示词，并保持产品在生图大模型的一致性。在豆包中直接粘贴返回值可一次性获取三张场景图"""
if __name__ == "__main__":
    # 1. 准备图片
    my_images = ['C:\\Users\\20832\\Desktop\\RPA项目文件夹\\豆包-生图自动化-v2\\2025-12-27\\imgs\\8721158310361_m_en_hd_1.jpg', 'C:\\Users\\20832\\Desktop\\RPA项目文件夹\\豆包-生图自动化-v2\\2025-12-27\\imgs\\8721158310361_a_en_hd_1.jpg', 'C:\\Users\\20832\\Desktop\\RPA项目文件夹\\豆包-生图自动化-v2\\2025-12-27\\imgs\\8721158310361_g_en_hd_1.jpg', 'C:\\Users\\20832\\Desktop\\RPA项目文件夹\\豆包-生图自动化-v2\\2025-12-27\\imgs\\8721158310361_g_en_hd_2.jpg', 'C:\\Users\\20832\\Desktop\\RPA项目文件夹\\豆包-生图自动化-v2\\2025-12-27\\imgs\\8721158310361_g_en_hd_3.jpg']

    # 2. 原始杂乱文本（模拟你提供的德语原文）
    original_messy_text = """产品标题：Hochbeet mit Gewächshaus-Aufsatz Rattan-Optik 120x40x140 cm；产品特点：Hochbeet-Farbe: Blaugrau Netz-Farbe: Grün Hochbeet-Material: PP (Polypropylen) Netzmaterial: PE (Polyethylen) Rohrmaterial: Eisen Hochbeet-Abmessungen: 120 x 40 x 44 cm (L x B x H) Gewächshaus-Abmessungen: 120 x 40 x 110 cm (L x B x H) Rohr-Abmessungen: 120 x 40 x 120 cm (L x B x H) Gesamtabmessungen: 120 x 40 x 140 cm (L x B x H) Mit wasserfestem Frühbeet-Aufsatz Zusammenbau erforderlich: Ja；产品描述：Dieses Hochbeet mit Gewächshausaufsatz bietet mit seinem stabilen Rahmen viel Platz zum Gedeihen deiner Pflanzen.Stabile Konstruktion: Das Hochbeet aus Polypropylen verfügt über einen starken Eisenrohr-Rahmen, an dem Pflanzen klettern und wachsen können.Praktischer Aufsatz: Das Hochbeet verfügt über eine wasserfeste Abdeckung aus Polyethylen, die deine Pflanzen vor extremen Temperaturen schützt und Insekten, Vögel und Kleintiere fernhält.Praktisches Design: Das Tomatenhaus verfügt über Reißverschlüsse zur Belüftung. Darüber hinaus gibt es Bänder an der Oberseite, mit denen sich das Netz leicht am Rohr befestigen lässt.Rattan-Optik: Das Hochbett im Rattan-Look verleiht deinem Außenbereich einen Hauch von natürlichem Charme.Vielseitig einsetzbar: Das Frühbeet bietet ausreichend Platz für deine Pflanzen, Gemüse, Kräuter und Blumen. Du kannst es im Garten, Innenhof, Balkon usw. verwenden."""

    # 3. 运行工作流
    # 注意：如果 gemini-2.5-flash 报错，请改用 gemini-2.0-flash-exp (当前最强多模态)
    final_result = workflow_generate_product_prompts(
        image_paths=my_images, 
        raw_text=original_messy_text
    )
    
    print("\n--- [最终生成的商业场景 Prompt] ---")
    print(final_result)